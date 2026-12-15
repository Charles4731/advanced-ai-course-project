"""静态地图、轨迹叠加和可复现的偏移演示。运行 python -m gridworld.visualize。"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from .env import GridWorld
from .maps import GridMap, State, build_map, load_config, shortest_path

INK, MUTED, GRID, FLOOR = "#1D344A", "#456078", "#D5E0E6", "#F5F8FA"
ROUTE, TURN = "#008572", "#CF531D"
NAMES = {"direct": "顺向", "offset": "错位", "switchback": "回折"}


def _style():
    fonts = ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei", "Noto Sans CJK JP")
    available = set(font_manager.get_font_names())
    family = next((f for f in fonts if f in available), "sans-serif")
    return {"font.family": family, "text.color": INK, "axes.titlecolor": INK,
            "figure.facecolor": "white", "axes.unicode_minus": False}


def _draw_route(ax, grid, path, *, width):
    """在连续直线路段上标方向，原地停留单独标记。"""
    if not path:
        return
    if path[0] not in grid.moves:
        raise ValueError("轨迹起点不是可通行格")
    for a, b in zip(path, path[1:]):
        if b not in grid.moves[a] or a == grid.goal:
            raise ValueError(f"非法轨迹 {a} -> {b}")
    points = np.asarray(path)[:, ::-1]
    ax.plot(*points.T, color=ROUTE, lw=width, solid_capstyle="round", zorder=3)
    directions = np.diff(points, axis=0)
    i = 0
    while i < len(directions):
        j = i + 1
        while j < len(directions) and np.array_equal(directions[j], directions[i]):
            j += 1
        dx, dy = directions[i]
        if dx == dy == 0:
            ax.scatter(*points[i], marker="x", color=TURN, s=width**2*10,
                       linewidths=width*0.65, zorder=6)
        elif (j - i) / grid.size >= 0.12:
            x, y = (points[i] + points[j]) / 2
            angle = {(1, 0): -90, (-1, 0): 90, (0, 1): 180, (0, -1): 0}[dx, dy]
            ax.scatter(x, y, marker=(3, 0, angle), s=width**2*15,
                       color=ROUTE, linewidths=0, zorder=4)
        i = j


def draw_map(ax, grid: GridMap, path=None, *, slips=(), compact=False):
    """绘到给定的 Matplotlib Axes。path 为逐步坐标，slips 为发生偏移的步号（从 1 开始）。"""
    n = grid.size
    bitmap = np.zeros((n, n), dtype=int)
    for cell in grid.walls:
        bitmap[cell] = 1
    ax.set_facecolor(FLOOR)
    lines = []
    for t in np.arange(n + 1) - 0.5:
        lines.extend([[(t, -0.5), (t, n-0.5)], [(-0.5, t), (n-0.5, t)]])
    ax.add_collection(LineCollection(lines, colors=GRID, linewidths=0.55 if n <= 20 else 0.32))
    # 在栅格线上方绘制整块墙体，明确区分墙和窄通道。
    ax.imshow(np.ma.masked_equal(bitmap, 0), cmap=ListedColormap([INK]),
              interpolation="nearest", origin="upper", zorder=2.5)
    ax.set(xlim=(-0.5, n-0.5), ylim=(n-0.5, -0.5), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=GRID, linewidth=0.9)
    width = (2.3 if compact else 3.3) * min(1, (20 / n)**0.5)
    trace = list(path) if path is not None else []
    _draw_route(ax, grid, trace, width=width)
    for t in slips:
        if not 1 <= t < len(trace):
            raise ValueError("偏移步号超出轨迹范围")
        if trace[t] != trace[t-1]:
            ax.scatter(*trace[t][::-1], s=width**2*8, facecolor="white",
                       edgecolor=TURN, linewidths=width*0.65, zorder=5)
    for pos, marker, color in [(grid.start, "o", ROUTE), (grid.goal, "D", TURN)]:
        ax.scatter(*pos[::-1], s=width**2*12, marker=marker, facecolor=color,
                   edgecolor="white", linewidths=0.9, clip_on=False, zorder=5)
    return ax


def _legend(fig, y, sampled=False):
    keys = [("o", ROUTE, "起点"), ("D", TURN, "终点"), ("s", INK, "墙体"),
            ("_", ROUTE, "移动路线" if sampled else "无偏移最短路")]
    if sampled:
        keys += [("o", TURN, "偏移落点"), ("x", TURN, "受阻停留")]
    handles = [Line2D([], [], linestyle="none", marker=m, markersize=8 if m != "_" else 18,
                      markerfacecolor="white" if name == "偏移落点" else color,
                      markeredgecolor=color, markeredgewidth=2.5 if m == "_" else 1.4,
                      label=name) for m, color, name in keys]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y), frameon=False,
               handlelength=1.3, handletextpad=0.6, columnspacing=1.8,
               ncol=len(handles), fontsize=10, labelcolor=INK)


def plot_overview(config=None):
    """按规模和布局绘制全部实验地图。"""
    cfg = load_config() if config is None else config
    g = cfg["grid"]
    layouts = [m["id"] for m in g["layouts"]]
    sizes = [g["base_size"] * k for k in g["scales"]]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(len(sizes), len(layouts), squeeze=False,
                                 figsize=(3.2*len(layouts)+1.25, 3.15*len(sizes)+1.75))
        fig.subplots_adjust(left=0.132, right=0.973, bottom=0.054, top=0.855,
                            wspace=0.13, hspace=0.21)
        fig.text(0.04, 0.951, "Gridworld  地图与最短路线", fontsize=20, weight="bold")
        _legend(fig, 0.907)
        for i, size in enumerate(sizes):
            for j, layout in enumerate(layouts):
                grid = build_map(size, layout, config=cfg)
                path = shortest_path(grid)
                ax = axes[i, j]
                draw_map(ax, grid, path, compact=True)
                if i == 0:
                    ax.set_title(NAMES.get(layout, layout), fontsize=14, pad=9, weight="bold")
                if j == 0:
                    ax.text(-0.245, 0.53, f"{size} × {size}", ha="center", fontsize=12,
                            weight="bold", transform=ax.transAxes)
                    ax.text(-0.245, 0.442, f"{len(grid.moves):,} 格可走", ha="center",
                            fontsize=9, color=MUTED, transform=ax.transAxes)
                ax.text(0.5, -0.082, f"{len(path)-1} 步", ha="center",
                        transform=ax.transAxes, fontsize=11, color=MUTED)
    return fig


def bfs_demo(env: GridWorld, seed: int) -> tuple[list[State], list[int]]:
    """每步从实际位置重算 BFS，仅用于检查环境，不提供训练数据。"""
    state, _ = env.reset(seed=seed)
    path, slips = [state], []
    while True:
        target = shortest_path(env.grid, state)[1]
        action = env.grid.moves[state].index(target)
        state, _, terminated, truncated, info = env.step(action)
        path.append(state)
        if info["slipped"]:
            slips.append(env.steps)
        if terminated or truncated:
            return path, slips


def plot_example(size=10, layout="offset", seed=11, *, config=None):
    """比较几何最短路和带真实动作偏移的一回合 BFS 演示。"""
    env = GridWorld(size, layout, config=config)
    grid = env.grid
    ref = shortest_path(grid)
    sample, slips = bfs_demo(env, seed)
    blocked = sum(a == b for a, b in zip(sample, sample[1:]))
    status = "到达终点" if sample[-1] == grid.goal else "超时"
    p, pl, pr = env.probabilities
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 7.5))
        fig.subplots_adjust(left=0.045, right=0.955, top=0.786, bottom=0.151, wspace=0.11)
        fig.text(0.045, 0.926, "动作偏移如何改变路线", fontsize=20, weight="bold")
        fig.text(0.045, 0.868, f"{size} × {size}  {NAMES.get(layout, layout)}图   /   "
                 f"每步用 BFS 重新选路   /   随机种子 {seed}", fontsize=11, color=MUTED)
        draw_map(axes[0], grid, ref)
        draw_map(axes[1], grid, sample, slips=slips)
        axes[0].set_title("无偏移参考路线", fontsize=14, pad=10, weight="bold")
        axes[1].set_title("实际移动轨迹", fontsize=14, pad=10, weight="bold")
        captions = [f"最短 {len(ref)-1} 步",
                    f"{len(sample)-1} 步{status}，偏移 {len(slips)} 次，受阻 {blocked} 次"]
        for ax, text in zip(axes, captions):
            ax.text(0.5, -0.07, text, ha="center", fontsize=11, transform=ax.transAxes)
        _legend(fig, 0.056, sampled=True)
        fig.text(0.955, 0.868, f"按指令 {p:.0%}   左偏 {pl:.0%}   右偏 {pr:.0%}",
                 ha="right", color=MUTED, fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--layout", default="offset")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=Path("outputs/gridworld"))
    opts = parser.parse_args()
    cfg = load_config()
    opts.output.mkdir(parents=True, exist_ok=True)
    example = plot_example(opts.size, opts.layout, opts.seed, config=cfg)
    for name, fig in [("overview", plot_overview(cfg)), ("example", example)]:
        dest = opts.output / f"{name}.png"
        fig.savefig(dest, dpi=165)
        plt.close(fig)
        print(dest)


if __name__ == "__main__":
    main()
