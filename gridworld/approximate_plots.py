"""同一地图和预算下的四种特征配置对照。"""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .approximate import ApproximateAgent
from .env import GridWorld
from .q_learning import greedy_policy
from .run_vi import _save_csv
from .tabular_plots import plot_sensitivity, route_figure
from .visualize import GRID, INK, MUTED, NAMES, ROUTE, TURN, _style

METHODS = {"tabular": ("表格法", "#354963"), "spatial": ("仅加区域", ROUTE),
           "walls": ("仅加墙面", TURN), "full": ("完整近似法", "#7052B6")}


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _main_rows(root, filename):
    for folder in ("tabular", "approximate"):
        for row in _read(root / folder / filename):
            if row["experiment"] == "main":
                yield {"variant": row.get("variant", "tabular"), **row}


def _maps(cfg):
    g = cfg["grid"]
    sizes = [g["base_size"] * scale for scale in g["scales"]]
    return sizes, [m["id"] for m in g["layouts"]]


def comparison(root, cfg):
    """按地图对齐各方法，额外预算仅在四种方法都有结果时使用。"""
    rows = defaultdict(dict)
    for r in _main_rows(root, "summary.csv"):
        key = int(r["size"]), r["layout"], int(r["budget"])
        rows[key][r["variant"]] = r
    sizes, layouts = _maps(cfg)
    matched, limits = [], {}
    for size in sizes:
        budgets = {b for s, _, b in rows if s == size}
        budgets.add(cfg["experiments"]["budget_steps"])
        for budget in sorted(budgets):
            if any(rows[size, name, budget].keys() != METHODS.keys() for name in layouts):
                if budget == cfg["experiments"]["budget_steps"]:
                    raise ValueError("主实验记录不完整，请使用相同配置运行两种 Q 学习")
                continue
            limits[size] = budget
            for name in layouts:
                group = rows[size, name, budget]
                for field in ("seeds", "episodes", "alpha", "epsilon", "vi_steps"):
                    if len({r[field] for r in group.values()}) != 1:
                        raise ValueError(f"{size} {name} 的 {field} 不一致")
                matched.extend(group[m] for m in METHODS)
    return matched, limits


def plot_learning(history, cfg, limits):
    sizes, layouts = _maps(cfg)
    main = cfg["experiments"]["budget_steps"] / 10000
    curves = defaultdict(lambda: defaultdict(list))
    vi = defaultdict(list)
    for r in history:
        size, layout, step = int(r["size"]), r["layout"], int(r["step"])
        if step <= limits[size]:
            curves[size, layout, r["variant"]][step].append(float(r["mean_return"]))
            if step == 0 and r["variant"] == "tabular":
                vi[size, layout].append(float(r["vi_steps"]))

    with plt.rc_context(_style()):
        fig, axes = plt.subplots(len(layouts), len(sizes), squeeze=False, figsize=(12.4, 9),
                                 sharex="col", sharey="col")
        fig.subplots_adjust(left=.095, right=.976, top=.79, bottom=.1, hspace=.18, wspace=.19)
        fig.text(.04, .934, "共享特征如何改变学习速度？", fontsize=19, weight="bold")
        caption = f"每条曲线取 {len(cfg['experiments']['train_seeds'])} 个种子的平均回报。回报越高，平均用步越少。"
        if max(limits.values()) > main * 10000:
            caption += f"灰底为 {main:g} 万步之后的补充实验。"
        fig.text(.04, .886, caption + "各列坐标范围不同。", color=MUTED, fontsize=10.5)
        handles = [Line2D([], [], color=color, lw=2.4, label=name) for name, color in METHODS.values()]
        handles.append(Line2D([], [], color=MUTED, ls="--", label="价值迭代参考回报"))
        fig.legend(handles=handles, bbox_to_anchor=(.5, .845), loc="center", ncol=len(handles),
                   frameon=False, fontsize=10)
        for col, size in enumerate(sizes):
            end = limits[size] / 10000
            axes[0, col].set_title(f"{size} × {size}", fontsize=13, pad=8, weight="bold")
            for row, layout in enumerate(layouts):
                ax = axes[row, col]
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, colors=MUTED, labelsize=9)
                ax.grid(axis="y", color=GRID, lw=.6)
                ax.set_xlim(-end*.01, end*1.01)
                if col == 0:
                    ax.set_ylabel(NAMES[layout], fontsize=12, color=INK, labelpad=10, weight="bold")
                if end > main:
                    ax.axvspan(main, end, color="#EFF3F7", zorder=-3)
                    ax.axvline(main, color=MUTED, ls=":", lw=1.1)
                ax.axhline(-np.mean(vi[size, layout]), color=MUTED, ls="--", lw=1.1)
                for variant, (_, color) in METHODS.items():
                    points = curves[size, layout, variant]
                    steps = sorted(points)
                    ax.plot(np.array(steps) / 10000, [np.mean(points[t]) for t in steps],
                            color=color, lw=1.8, alpha=.94)
        fig.text(.53, .037, "训练交互步数（万步）", ha="center", fontsize=11)
    return fig


def plot_ablation(rows, cfg, limits):
    sizes, layouts = _maps(cfg)
    main = cfg["experiments"]["budget_steps"]
    index = {(int(r["size"]), r["layout"], int(r["budget"]), r["variant"]): r for r in rows}
    bounds = "、".join(f"{n} × {n} 为 {limits[n]/10000:g} 万步" for n in sizes)
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(13, 7.1))
        fig.subplots_adjust(left=.114, right=.965, bottom=.152, top=.744, wspace=.13)
        fig.text(.034, .917, "特征消融对照", fontsize=20, weight="bold")
        fig.text(.035, .86, f"各方法均保留位置特征。右图训练上限按地图大小区分，{bounds}。",
                 fontsize=10.5, color=MUTED)
        titles = [f"训练 {main/10000:g} 万步后的成功率", "首次连续达标的中位步数（万步）"]
        for i, ax in enumerate(axes):
            ax.set_axis_off()
            ax.set_xlim(0, len(METHODS))
            ax.set_ylim(len(sizes) * len(layouts), -.55)
            ax.set_title(titles[i], pad=12, fontsize=13, weight="bold")
            for j, (name, _) in enumerate(METHODS.values()):
                ax.text(j+.5, -.32, name, ha="center", va="center", fontsize=10.5, color=MUTED)
        for group, size in enumerate(sizes):
            for k, layout in enumerate(layouts):
                y = group * len(layouts) + k
                axes[0].text(-.12, y+.5, f"{size} × {size}   {NAMES[layout]}", ha="right",
                             va="center", fontsize=10.5)
                last = [index[size, layout, limits[size], m] for m in METHODS]
                best = min((float(r["median_confirmed_step"]) for r in last
                            if r["confirmed_count"] == r["seeds"]), default=None)
                for j, method in enumerate(METHODS):
                    rate = float(index[size, layout, main, method]["success_rate"])
                    base = "#EDF2F6" if group % 2 == 0 else "#F5F7FA"
                    shade = plt.get_cmap("BuGn")(.06 + rate * .73)
                    axes[0].add_patch(Rectangle((j, y), 1, 1, fc=shade, ec="white", lw=2))
                    axes[0].text(j+.5, y+.5, f"{rate:.1%}", ha="center", va="center",
                                 color="white" if rate > .69 else INK, fontsize=11)
                    r = last[j]
                    value = r["median_confirmed_step"]
                    label = f"{float(value)/10000:g}" if value else "未达标"
                    color = INK
                    if r["confirmed_count"] != r["seeds"]:
                        color = TURN
                        if value:
                            label += f"  ({r['confirmed_count']}/{r['seeds']})"
                    elif float(value) == best:
                        base, color = ROUTE, "white"
                    axes[1].add_patch(Rectangle((j, y), 1, 1, fc=base, ec="white", lw=2))
                    axes[1].text(j+.5, y+.5, label, fontsize=10.5, ha="center", va="center",
                                 color=color, weight="bold" if color == "white" else "normal")
        fig.text(.035, .088, "左图颜色越深，成功率越高。右图绿色标出每行所有种子均达标的方案中，中位步数最少的一组或多组。",
                 color=MUTED, fontsize=10)
        fig.text(.035, .044, "橙色表示有种子未达标。括号为达标种子数 / 全部种子数，中位数仅统计达标者。未达标表示没有种子达标。",
                 color=MUTED, fontsize=10)
    return fig


def plot_routes(root, cfg, limits):
    size = max(limits)
    seed = cfg["experiments"]["train_seeds"][0]
    env = GridWorld(size, "switchback", config=cfg)
    rows = {r["variant"]: r for r in _main_rows(root, "final.csv")
            if int(r["size"]) == size and r["layout"] == env.grid.layout
            and int(r["seed"]) == seed and int(r["budget"]) == limits[size]}
    examples, colors = [], []
    with (np.load(root / "tabular" / "tables.npz", allow_pickle=False) as tables,
          np.load(root / "approximate" / "weights.npz", allow_pickle=False) as weights):
        for method, (name, color) in METHODS.items():
            if method == "tabular":
                mask = greedy_policy(tables[rows[method]["table_key"]], env.grid.goal,
                                     random_ties=cfg["methods"]["q"]["random_tie_break"])
            else:
                agent = ApproximateAgent(env, method)
                agent.load_weights(weights[rows[method]["weight_key"]])
                _, mask = agent.snapshot()
            examples.append((name, mask))
            colors.append(color)
    return route_figure(env, seed, examples, colors, caption=f" · 训练 {limits[size]/10000:g} 万步")


def make_plots(root, cfg):
    output = root / "approximate"
    matched, limits = comparison(root, cfg)
    _save_csv(output / "comparison.csv", matched)
    full = [r for r in _read(output / "history.csv") if r["variant"] == "full"]
    for name, draw in [
        ("learning", lambda: plot_learning(_main_rows(root, "history.csv"), cfg, limits)),
        ("ablation", lambda: plot_ablation(matched, cfg, limits)),
        ("sensitivity", lambda: plot_sensitivity(full, cfg, method="完整近似法")),
        ("routes", lambda: plot_routes(root, cfg, limits)),
    ]:
        fig = draw()
        fig.savefig(output / f"{name}.png", dpi=155)
        plt.close(fig)
