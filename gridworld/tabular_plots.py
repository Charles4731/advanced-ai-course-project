"""从检查点和训练终点记录绘制学习曲线、参数对照和配对轨迹。"""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .env import GridWorld
from .evaluation import replay_episode
from .tabular import greedy_policy
from .visualize import GRID, INK, MUTED, NAMES, ROUTE, TURN, _style, draw_map

COLORS = [ROUTE, "#5256B0", TURN]


def _axes(axes, stop, main):
    for i, ax in enumerate(axes):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        ticks = np.linspace(0, stop, 5 if stop > main else 6)
        if stop > 3 * main:
            ticks = np.sort(np.unique(np.append(ticks, main)))
        ax.set_xticks(ticks)
        ax.set_xlim(-.02*stop, 1.025*stop)
        if stop > main:
            ax.axvspan(main, stop, color="#EFF3F7", zorder=-3)
            ax.axvline(main, ls=":", color=MUTED, lw=1.3)
        if i == 1:
            ax.set_ylim(-.045, 1.045)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xlabel("训练交互步数（万步）", labelpad=6, color=INK)


def _series(axes, rows, color):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["step"])].append(r)
    steps = sorted(groups)
    x = np.asarray(steps) / 10000
    for ax, field in zip(axes, ("mean_return", "success_rate")):
        samples = np.array([[float(r[field]) for r in groups[t]] for t in steps])
        y = samples.mean(axis=1)
        low, high = samples.min(axis=1), samples.max(axis=1)
        ax.fill_between(x, low, high, color=color, alpha=.12, linewidth=0)
        ax.plot(x, y, lw=1.9, color=color, marker="o", markersize=2.5)
    return float(np.mean([float(r["vi_steps"]) for r in groups[0]]))


def _frame(title, subtitle, columns):
    fig, axes = plt.subplots(2, columns, sharex="col", squeeze=False,
                             figsize=(12 if columns == 3 else 10.2, 7.5))
    fig.subplots_adjust(left=.099, right=.97, top=.756, bottom=.1,
                        hspace=.17, wspace=.25)
    fig.text(.043, .93, title, fontsize=19, weight="bold")
    fig.text(.043, .874, subtitle, fontsize=10.5, color=MUTED)
    axes[0, 0].set_ylabel("平均回报", color=INK, labelpad=7)
    axes[1, 0].set_ylabel("成功率", color=INK, labelpad=7)
    return fig, axes


def plot_learning(rows, cfg):
    ex, g = cfg["experiments"], cfg["grid"]
    main = ex["budget_steps"] / 10000
    rows = [r for r in rows if r["experiment"] == "main"]
    subtitle = f"实线为 {len(ex['train_seeds'])} 个种子的均值，色带为最小值至最大值。"
    if any(int(r["step"]) > ex["budget_steps"] for r in rows):
        subtitle += f"灰底为超过 {main:g} 万步的补充实验。各列横轴范围不同。"
    sizes = [g["base_size"] * scale for scale in g["scales"]]
    with plt.rc_context(_style()):
        fig, axes = _frame("表格 Q 学习在不同地图上的表现", subtitle, len(sizes))
        for col, size in enumerate(sizes):
            subset = [r for r in rows if int(r["size"]) == size]
            stop = max(int(r["step"]) for r in subset) / 10000
            _axes(axes[:, col], stop, main)
            axes[0, col].set_title(f"{size} × {size}", fontsize=13, weight="bold", pad=9)
            handles = []
            for m, color in zip(g["layouts"], COLORS):
                name = m["id"]
                vi = _series(axes[:, col], [r for r in subset if r["layout"] == name], color)
                axes[0, col].axhline(-vi, ls="--", color=color, lw=1, alpha=.85)
                handles.append(Line2D([], [], color=color, lw=2, label=NAMES[name]))
        handles.append(Line2D([], [], color=INK, ls="--", label="价值迭代参考回报"))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.51, .819),
                   ncol=len(handles), frameon=False, fontsize=10, labelcolor=INK)
    return fig


def plot_sensitivity(rows, cfg, *, method="表格法"):
    ex, q = cfg["experiments"], cfg["methods"]["q"]
    sens = ex["sensitivity"]
    size, layout = sens["size"], sens["layout"]
    budget = ex["budget_steps"] / 10000
    rows = [r for r in rows if int(r["size"]) == size and r["layout"] == layout
            and int(r["step"]) <= ex["budget_steps"]]
    title = f"{method}在 {size} × {size} {NAMES[layout]}图的参数敏感性"
    subtitle = (f"每次只改变一个参数。线为 {len(ex['train_seeds'])} 个种子的均值，"
                f"色带为种子间范围，虚线为价值迭代参考回报。")
    with plt.rc_context(_style()):
        fig, axes = _frame(title, subtitle, 2)
        fig.subplots_adjust(top=.719)
        for i, (field, fixed, label) in enumerate([
                ("epsilon", "alpha", "探索率"), ("alpha", "epsilon", "学习率")]):
            _axes(axes[:, i], budget, budget)
            held = "学习率" if i == 0 else "探索率"
            axes[0, i].set_title(f"改变{label}，固定{held} {q[fixed]:g}",
                                 fontsize=12, weight="bold", pad=32)
            handles = []
            for value, color in zip(sens[field], COLORS):
                group = [r for r in rows if float(r[fixed]) == q[fixed] and float(r[field]) == value]
                vi = _series(axes[:, i], group, color)
                handles.append(Line2D([], [], color=color, lw=2, label=f"{value:g}"))
            axes[0, i].axhline(-vi, ls="--", color=MUTED, lw=1.3)
            axes[0, i].legend(handles=handles, bbox_to_anchor=(.5, 1.13), loc="upper center",
                              frameon=False, ncol=3, fontsize=10)
    return fig


def plot_routes(output, cfg, reference):
    """展示最大回折图、第一个种子、最终评估的第一回合。"""
    seed = cfg["experiments"]["train_seeds"][0]
    size = cfg["grid"]["base_size"] * max(cfg["grid"]["scales"])
    env = GridWorld(size, "switchback", config=cfg)
    with (output / "final.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == "main"
                and int(r["size"]) == size and r["layout"] == env.grid.layout
                and int(r["seed"]) == seed]
    examples = []
    with np.load(output / "tables.npz", allow_pickle=False) as tables:
        for row in sorted(rows, key=lambda r: int(r["budget"])):
            mask = greedy_policy(tables[row["table_key"]], env.grid.goal,
                                 random_ties=cfg["methods"]["q"]["random_tie_break"])
            examples.append((f"表格法 · {int(row['budget'])/10000:g} 万步", mask))
    with np.load(reference, allow_pickle=False) as data:
        examples.append(("价值迭代", data[f"switchback_{size}_policy"]))
    return route_figure(env, seed, examples, [TURN, ROUTE, COLORS[1]])


def route_figure(env, seed, examples, colors, *, caption=""):
    """各栏使用同一个评估回合，失败轨迹标明超时的位置。"""
    size = env.grid.size
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, len(examples), figsize=(4.25*len(examples), 6.0))
        fig.subplots_adjust(left=.035, right=.965, wspace=.12, bottom=.145, top=.76)
        fig.text(.035, .91, f"{size} × {size} 回折图的策略轨迹{caption}", fontsize=18, weight="bold")
        fig.text(.035, .84, f"种子 {seed} 的首个最终评估回合，逐步使用相同的偏移与并列选择随机数。",
                 fontsize=10.5, color=MUTED)
        for ax, (name, policy), color in zip(axes, examples, colors):
            path = replay_episode(env, policy, seed)
            draw_map(ax, env.grid)
            ax.plot(*np.asarray(path).T[::-1], lw=2, color=color, zorder=3)
            success = path[-1] == env.grid.goal
            if not success:
                ax.scatter(*path[-1][::-1], marker="X", s=72, color=TURN, edgecolor="white",
                           linewidth=.7, zorder=6)
            blocked = sum(a == b for a, b in zip(path, path[1:]))
            ax.set_title(name, fontsize=12, weight="bold", pad=9)
            result = "到达终点" if success else "超时"
            ax.text(.5, -.1, f"{len(path)-1} 步{result}，受阻 {blocked} 次",
                    transform=ax.transAxes, ha="center", fontsize=10, color=INK)
    return fig


def make_plots(output, cfg, reference):
    with (output / "history.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for name, plot in [("learning", plot_learning), ("sensitivity", plot_sensitivity)]:
        fig = plot(rows, cfg)
        fig.savefig(output / f"{name}.png", dpi=165)
        plt.close(fig)
    fig = plot_routes(output, cfg, reference)
    fig.savefig(output / "routes.png", dpi=165)
    plt.close(fig)
