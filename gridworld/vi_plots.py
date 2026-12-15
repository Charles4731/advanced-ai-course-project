"""价值迭代的空间分布和规划曲线。"""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .maps import DELTAS
from .visualize import FLOOR, GRID, INK, MUTED, NAMES, ROUTE, TURN, _style


def _grid(ax, n):
    ax.set(xticks=[], yticks=[], xlim=(-.5, n-.5), ylim=(n-.5, -.5))
    ax.set_xticks(np.arange(n+1)-.5, minor=True)
    ax.set_yticks(np.arange(n+1)-.5, minor=True)
    ax.grid(which="minor", color=GRID, alpha=.65, linewidth=.45 if n < 40 else .25)
    ax.tick_params(which="both", length=0)
    for edge in ax.spines.values():
        edge.set_color(GRID)


def plot_solution(grid, result, gamma):
    """绘制折扣价值及每格的贪心动作，并列时显示多个方向。"""
    n = grid.size
    values, mask = result.values, result.policy
    cmap = LinearSegmentedColormap.from_list("value", ["#175684", "#20978F", "#89CFB1", "#FFF5C3"])
    cmap = cmap.with_extremes(bad=INK)
    with plt.rc_context(_style()):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 7.45))
        fig.subplots_adjust(left=.045, right=.955, top=.79, bottom=.125, wspace=.13)
        fig.text(.045, .925, f"{n} × {n} {NAMES[grid.layout]}图的价值与策略",
                 fontsize=20, weight="bold")
        fig.text(.045, .867, f"折扣因子 {gamma:g}     /     收敛轮数 {result.history[-1].index}"
                 f"     /     起点价值 {values[grid.start]:.2f}", fontsize=11, color=MUTED)
        image = left.imshow(values, origin="upper", interpolation="nearest", cmap=cmap)
        left.set_title("状态价值", fontsize=14, weight="bold", pad=10)
        if n <= 10:
            for (r, c) in grid.moves:
                v = values[r, c]
                color = "white" if image.norm(v) < .4 else INK
                left.text(c, r, f"{v:.1f}", ha="center", va="center", color=color, fontsize=9)
        bar = fig.colorbar(image, cax=left.inset_axes([.04, -.091, .92, .035]),
                           orientation="horizontal")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=5)

        tiles = np.where(np.isnan(values), 1, 0)
        tiles[grid.start], tiles[grid.goal] = 2, 3
        right.imshow(tiles, cmap=ListedColormap([FLOOR, INK, ROUTE, TURN]),
                     vmin=0, vmax=3, origin="upper", interpolation="nearest")
        _grid(left, n)
        _grid(right, n)
        right.set_title("贪心策略", fontsize=14, weight="bold", pad=10)
        r, c, a = np.nonzero(mask)
        dr, dc = np.array(DELTAS)[a].T
        tied = mask[r, c].sum(axis=1) > 1
        for selected, length, pivot in [(~tied, .58, "mid"), (tied, .41, "tail")]:
            if not selected.any():
                continue
            colors = ["white" if p == grid.start else INK for p in zip(r[selected], c[selected])]
            right.quiver(c[selected], r[selected], dc[selected]*length, dr[selected]*length,
                         angles="xy", scale_units="xy", scale=1, pivot=pivot, color=colors,
                         units="xy", width=.055, headwidth=4.5, headlength=4.3, zorder=3)
        handles = [Patch(color=color, label=label) for color, label in
                   [(ROUTE, "起点"), (TURN, "终点"), (INK, "墙体")]]
        right.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.048),
                     ncol=3, frameon=False, fontsize=10, handlelength=1.1, labelcolor=INK)
    return fig


def plot_convergence(history, cfg):
    """每列一种规模。残差用对数轴，评估回报和成功率采用种子均值。"""
    g, exp = cfg["grid"], cfg["experiments"]
    sizes = [g["base_size"]*k for k in g["scales"]]
    layouts = [item["id"] for item in g["layouts"]]
    colors = [ROUTE, "#5261B0", TURN]
    grouped = defaultdict(lambda: defaultdict(list))
    for row in history:
        grouped[row["size"], row["layout"]][row["sweep"]].append(row)
    tol = cfg["methods"]["vi"]["tolerance"]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(3, len(sizes), figsize=(12, 9.5), sharex="col", squeeze=False)
        fig.subplots_adjust(left=.105, right=.97, top=.814, bottom=.078,
                            hspace=.22, wspace=.25)
        fig.text(.043, .94, "价值迭代的收敛与策略表现", fontsize=20, weight="bold")
        e = exp["evaluation"]["checkpoint_episodes"]
        fig.text(.043, .898, f"每轮使用 {len(exp['train_seeds'])} 个随机种子，每个种子评估 {e} 回合",
                 color=MUTED, fontsize=11)
        handles = [Line2D([], [], color=color, lw=2.2, label=NAMES[layout])
                   for layout, color in zip(layouts, colors)]
        handles.append(Line2D([], [], color=MUTED, ls="--", label=f"停止阈值 {tol:g}"))
        fig.legend(handles=handles, ncol=len(handles), loc="center right",
                   bbox_to_anchor=(.98, .906), frameon=False, labelcolor=INK)
        for col, size in enumerate(sizes):
            change, reward, success = axes[:, col]
            change.set_title(f"{size} × {size}", fontsize=13, weight="bold", pad=10)
            change.set_yscale("log")
            change.axhline(tol, ls="--", lw=1.2, color=MUTED)
            change.set_ylim(tol/5, 2)
            change.set_yticks([1., 1e-2, 1e-4, 1e-6, 1e-8])
            success.set_ylim(-.05, 1.05)
            success.set_yticks([0, .25, .5, .75, 1])
            success.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            success.set_xlabel("规划轮数", labelpad=6, color=INK)
            success.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            for ax in (change, reward, success):
                ax.spines[:].set_visible(False)
                ax.grid(axis="y", color=GRID, linewidth=.7)
                ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=9)
                ax.margins(x=.025, y=.06)
            for layout, color in zip(layouts, colors):
                rows = grouped[size, layout]
                x = sorted(rows)
                delta = [rows[k][0]["delta"] for k in x[1:]]
                change.plot(x[1:], delta, color=color, lw=1.9)
                for ax, field in [(reward, "mean_return"), (success, "success_rate")]:
                    means = [np.mean([r[field] for r in rows[k]]) for k in x]
                    ax.plot(x, means, color=color, lw=1.9)
        for ax, label in zip(axes[:, 0], ("最大价值变化", "平均回报", "成功率")):
            ax.set_ylabel(label, fontsize=11, labelpad=8, color=INK)
    return fig
