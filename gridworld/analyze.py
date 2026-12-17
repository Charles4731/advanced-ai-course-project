"""按照地图、种子和预算对齐实验记录，重放最大回折图的独立终评。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from . import ApproximateAgent, GridWorld, load_config
from .approximate_plots import METHODS
from .benchmark import records
from .evaluation import replay_paths
from .q_experiments import conditions
from .q_learning import greedy_policy
from .run_vi import _save_csv
from .visualize import GRID, MUTED, _style, draw_map


def _key(row):
    return int(row["size"]), row["layout"], row["variant"], int(row["seed"])


def _outcome(reference, current):
    """先比较能否在共同上限内达标。两者均未达标时无法排序。"""
    if not reference and not current:
        return "neither"
    if not current:
        return "unconfirmed"
    if not reference:
        return "only_candidate"
    if int(current) == int(reference):
        return "equal"
    return "earlier" if int(current) < int(reference) else "later"


def paired_results(root, cfg):
    ex = cfg["experiments"]
    budget = ex["budget_steps"]
    saved = {}
    for r in records(root, "final.csv"):
        if r["experiment"] == "main":
            key = (*_key(r), int(r["budget"]))
            if key in saved:
                raise ValueError(f"重复的终评记录 {key}")
            saved[key] = r
    curves = defaultdict(list)
    for r in records(root, "history.csv"):
        if r["experiment"] == "main":
            curves[_key(r)].append(r)
    paired = []
    for size, layout, kind, *_ in conditions(cfg):
        if kind != "main":
            continue
        limit = ex["supplementary"].get(str(size), {}).get("budget_steps", budget)
        for seed in ex["train_seeds"]:
            base = saved[size, layout, "tabular", seed, limit]
            for method in METHODS:
                key = size, layout, method, seed
                primary, end = saved[*key, budget], saved[*key, limit]
                curve = sorted(curves[key], key=lambda r: int(r["step"]))
                if (int(curve[-1]["step"]) != limit or any(
                        e[f] != base[f] for e in (primary, end)
                        for f in ("alpha", "epsilon", "episodes", "vi_steps"))):
                    raise ValueError(f"实验参数或预算不匹配 {key}")
                passed = sum(r["passed"] == "True" for r in curve[-10:])
                paired.append(dict(
                    size=size, layout=layout, seed=seed, variant=method,
                    primary_budget=budget, primary_return=primary["mean_return"],
                    primary_success=primary["success_rate"], primary_confirmed=primary["confirmed_step"],
                    budget=limit, first_goal_step=end["first_goal_step"],
                    confirmed_step=end["confirmed_step"], reference_step=base["confirmed_step"],
                    vs_tabular=_outcome(base["confirmed_step"], end["confirmed_step"]),
                    tail_passes=passed, tail_checks=min(10, len(curve)),
                    mean_return=end["mean_return"], success_rate=end["success_rate"],
                    vi_steps=end["vi_steps"], train_goals=end["train_goals"]))
    return paired, saved


def _visit_stats(paths, env):
    """每格按到访过的回合数计数。穿过墙体最右一列才算过门。"""
    grid = env.grid
    spec = env.config["grid"]
    width = grid.size // spec["base_size"]
    gate1, gate2 = [(c+1)*width for c in sorted(spec["wall_columns"])]
    visits = np.zeros((grid.size, grid.size), dtype=int)
    first = second = successes = steps = blocked = repeats = count = 0
    for path in paths:
        unique = set(path)
        for state in unique:
            visits[state] += 1
        farthest = max(col for _, col in unique)
        first += farthest >= gate1
        second += farthest >= gate2
        successes += path[-1] == grid.goal
        steps += len(path) - 1
        blocked += sum(a == b for a, b in zip(path, path[1:]))
        repeats += len(path) - len(unique)
        count += 1
    return visits, dict(episodes=count, first_gate=first, second_gate=second, successes=successes,
                        steps=steps, blocked=blocked, revisits=repeats)


def trace_policies(root, cfg, saved):
    size = cfg["grid"]["base_size"] * max(cfg["grid"]["scales"])
    ex = cfg["experiments"]
    budget = ex["supplementary"][str(size)]["budget_steps"]
    layout = "switchback"
    env = GridWorld(size, layout, config=cfg)
    totals = {m: np.zeros((size, size), int) for m in METHODS}
    rows = []
    with (np.load(root / "tabular/tables.npz", allow_pickle=False) as tables,
          np.load(root / "approximate/weights.npz", allow_pickle=False) as weights):
        for method in METHODS:
            for seed in ex["train_seeds"]:
                r = saved[size, layout, method, seed, budget]
                if method == "tabular":
                    policy = greedy_policy(tables[r["table_key"]], env.grid.goal,
                                           random_ties=cfg["methods"]["q"]["random_tie_break"])
                else:
                    agent = ApproximateAgent(env, method)
                    agent.load_weights(weights[r["weight_key"]])
                    _, policy = agent.snapshot()
                count = int(r["episodes"])
                visits, stats = _visit_stats(replay_paths(env, policy, seed, count), env)
                if (stats["steps"]/count != float(r["mean_steps"])
                        or stats["successes"]/count != float(r["success_rate"])):
                    raise ValueError(f"轨迹重放与原终评不一致 {method} {seed}")
                totals[method] += visits
                rows.append(dict(size=size, layout=layout, budget=budget,
                                 variant=method, seed=seed, **stats))
    return env.grid, totals, rows


def summaries(root, pairs):
    """分别按地图计算达标、独立终评和串行计时。计时记录可单独生成。"""
    timing = defaultdict(list)
    path = root / "analysis/timing.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                timing[int(r["size"]), r["layout"], r["method"]].append(float(r["seconds"]))
    with (root / "vi/summary.csv").open(encoding="utf-8", newline="") as f:
        vi = {(int(r["size"]), r["layout"]): r for r in csv.DictReader(f)}
    by_map = defaultdict(list)
    for row in pairs:
        by_map[row["size"], row["layout"], row["variant"]].append(row)

    summary = []
    for (size, layout, method), rows in by_map.items():
        ref = vi[size, layout]
        if method == "tabular":
            times = timing[size, layout, "vi"]
            summary.append(dict(size=size, layout=layout, variant="vi", sweeps=ref["sweeps"],
                                mean_return=ref["mean_return"], return_std=ref["mean_return_std"],
                                success_rate=ref["success_rate"],
                                serial_seconds=median(times) if times else None))
        reached = [int(r["confirmed_step"]) for r in rows if r["confirmed_step"]]
        goals = [int(r["first_goal_step"]) for r in rows if r["first_goal_step"]]
        scores = [float(r["mean_return"]) for r in rows]
        times = timing[size, layout, method]
        summary.append(dict(
            size=size, layout=layout, variant=method, seeds=len(rows),
            primary_budget=rows[0]["primary_budget"],
            primary_return=mean(float(r["primary_return"]) for r in rows),
            primary_success=mean(float(r["primary_success"]) for r in rows),
            primary_confirmed=sum(bool(r["primary_confirmed"]) for r in rows),
            serial_seconds=median(times) if times else None,
            budget=rows[0]["budget"], first_goal_count=len(goals),
            median_first_goal=median(goals) if goals else None,
            confirmed_count=len(reached), median_confirmed=median(reached) if reached else None,
            earlier_than_tabular=sum(r["vs_tabular"] == "earlier" for r in rows),
            tail_passes=sum(r["tail_passes"] for r in rows),
            tail_checks=sum(r["tail_checks"] for r in rows),
            mean_return=mean(scores), return_std=stdev(scores) if len(scores) > 1 else None,
            success_rate=mean(float(r["success_rate"]) for r in rows)))
    return summary


def visit_plot(grid, totals, rows):
    cmap = LinearSegmentedColormap.from_list("visits", ["#F5F8FA", "#9CDBD1", "#008572", "#00473F"])
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.9))
    fig.subplots_adjust(left=.034, right=.968, bottom=.226, top=.775, wspace=.098)
    fig.text(.034, .918, f"{grid.size} × {grid.size} 回折图上，智能体走到了哪里？",
             fontsize=18, weight="bold")
    n = totals["tabular"][grid.start]
    fig.text(.034, .855, f"训练 {rows[0]['budget']/10000:g} 万步后，每组重放 {n:,} 个独立终评回合。"
             "每个格子的颜色表示到访过该格的回合比例，同一回合重复经过只计一次。",
             fontsize=10.8, color=MUTED)
    for ax, (method, (name, _)) in zip(axes, METHODS.items()):
        group = [r for r in rows if r["variant"] == method]
        first, second, goals = [sum(r[f] for r in group)
                                for f in ("first_gate", "second_gate", "successes")]
        fraction = sum(r["revisits"] for r in group) / sum(r["steps"] for r in group)
        draw_map(ax, grid)
        image = ax.imshow(totals[method]/n, cmap=cmap, norm=PowerNorm(.5, vmin=0, vmax=1),
                          origin="upper", interpolation="nearest", zorder=0)
        ax.set_title(name, pad=8, weight="bold", fontsize=12)
        ax.text(.5, -.091, f"通过第一道门 {first} 次  ·  第二道门 {second} 次",
                transform=ax.transAxes, ha="center", fontsize=9.5, color=MUTED)
        ax.text(.5, -.18, f"成功 {goals/n:.1%}    重访步数占比 {fraction:.1%}",
                transform=ax.transAxes, ha="center", fontsize=10, weight="bold")
    bar = fig.colorbar(image, cax=fig.add_axes([.04, .073, .30, .022]), orientation="horizontal")
    bar.set_ticks([0, .01, .05, .25, .5, 1.], labels=["0", "1%", "5%", "25%", "50%", "100%"])
    bar.ax.tick_params(labelsize=9, colors=MUTED, length=0)
    bar.outline.set_visible(False)
    fig.text(.395, .059, "圆点为起点，菱形为终点。重访包括撞墙停留和返回本回合已经到过的格子。",
             fontsize=10, color=MUTED)
    return fig


def milestone_plot(grid, pairs):
    subset = [r for r in pairs if r["size"] == grid.size and r["layout"] == grid.layout]
    budget = subset[0]["budget"] / 10000
    count = len(subset) // len(METHODS)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5))
    fig.subplots_adjust(left=.106, right=.96, top=.706, bottom=.183, wspace=.16)
    fig.text(.038, .91, f"{grid.size} × {grid.size} 回折图上的两种学习进度", fontsize=18, weight="bold")
    fig.text(.038, .835, f"每行有 {count} 个训练种子。圆点为单个种子，竖线与数字为中位数。"
             "横轴均为交互步数（万步），左右量程不同。", color=MUTED, fontsize=10.5)
    for ax, (field, title) in zip(axes, [
            ("first_goal_step", "训练中首次到达终点"), ("confirmed_step", "关闭探索后首次连续达标")]):
        data = [float(r[field])/10000 for r in subset if r[field]]
        extent = budget if field == "confirmed_step" or not data else max(data)*1.2
        ax.set_title(title, fontsize=13, pad=12, weight="bold")
        ax.set(xlim=(-.01*extent, 1.04*extent), ylim=(len(METHODS)-.5, -.5))
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=.65)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        for j, (method, (name, color)) in enumerate(METHODS.items()):
            values = [float(r[field])/10000 for r in subset if r["variant"] == method and r[field]]
            if ax is axes[0]:
                ax.text(-.04*extent, j, name, va="center", ha="right", color=color, weight="bold")
            ax.axhline(j, color="#EFF3F6", lw=1, zorder=-1)
            if values:
                mid = median(values)
                offsets = (np.arange(len(values)) - (len(values)-1)/2) * .105
                ax.scatter(values, j+offsets, s=34, c=color, edgecolors="white", lw=.7, zorder=3)
                ax.vlines(mid, j-.32, j+.32, color=color, lw=2.2)
                label = f"{mid:.1f}" if field == "first_goal_step" else f"{mid:g}"
                if len(values) != count:
                    label += f" ({len(values)}/{count})"
                ax.text(max(values)+.032*extent, j, label, color=color, va="center", weight="bold")
            else:
                ax.text(.06*extent, j, f"{budget:g} 万步内均未达标", color=color, va="center")
    fig.text(.038, .054, "左图保留训练中的随机探索。右图要求连续三个检查点成功率至少 90%，"
             "且平均步数不超过同种子价值迭代参考值的 1.2 倍。", color=MUTED, fontsize=10)
    return fig


def analyze(root, cfg):
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pairs, saved = paired_results(root, cfg)
    summary = summaries(root, pairs)
    grid, totals, traces = trace_policies(root, cfg, saved)
    _save_csv(out / "paired.csv", pairs)
    _save_csv(out / "paths.csv", traces)
    fields = dict.fromkeys(k for r in summary for k in r)
    _save_csv(out / "summary.csv", [{**fields, **row} for row in summary])
    with plt.rc_context(_style()):
        for name, fig in [("visits", visit_plot(grid, totals, traces)),
                          ("milestones", milestone_plot(grid, pairs))]:
            fig.savefig(out / f"{name}.png", dpi=155)
            plt.close(fig)
    print(f"已配对 {len(pairs)} 条主实验轨迹，核对 {sum(r['episodes'] for r in traces)} 个回合。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    analyze(parser.parse_args().root, load_config())
