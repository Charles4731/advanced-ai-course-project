"""表格 Q 学习实验。训练和达标判定分离，参考策略仅参与评估。"""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import GridWorld
from .evaluation import EvaluationBatch
from .maps import load_config
from .run_vi import _save_csv
from .tabular import train_stages


def conditions(cfg):
    """主实验和单因素实验共享默认组合，避免重复训练。"""
    grid = cfg["grid"]
    q = cfg["methods"]["q"]
    for scale in grid["scales"]:
        for layout in grid["layouts"]:
            yield grid["base_size"] * scale, layout["id"], "main", q["alpha"], q["epsilon"]
    vary = cfg["experiments"]["sensitivity"]
    if "tabular" in vary["methods"]:
        for field in ("epsilon", "alpha"):
            for x in vary[field]:
                if x != q[field]:
                    yield (vary["size"], vary["layout"], field,
                           x if field == "alpha" else q["alpha"],
                           x if field == "epsilon" else q["epsilon"])


def score_history(history, reference_steps, ev):
    """比较同种子检查点，第一次连续达标的末尾记为确认步数。"""
    streak, confirmed = 0, None
    rows = []
    for row in history:
        passed = (row["success_rate"] >= ev["success_min"] and
                  row["mean_steps"] <= reference_steps * ev["mean_steps_max_ratio_to_vi"])
        streak = streak + 1 if passed else 0
        if streak == ev["consecutive_checkpoints"] and confirmed is None:
            confirmed = row["step"]
        rows.append({**row, "vi_steps": reference_steps, "passed": passed})
    return rows, confirmed


def summarize(final):
    grouped = defaultdict(list)
    keys = ("size", "layout", "experiment", "alpha", "epsilon", "budget")
    for row in final:
        grouped[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for key, rows in grouped.items():
        reached = [r["confirmed_step"] for r in rows if r["confirmed_step"] is not None]
        stats = dict(zip(keys, key))
        stats.update(seeds=len(rows), episodes=sum(r["episodes"] for r in rows),
                     parameters=rows[0]["parameters"], confirmed_count=len(reached),
                     median_confirmed_step=float(np.median(reached)) if reached else None)
        for field in ("mean_steps", "mean_return", "success_rate", "vi_steps",
                      "training_seconds", "evaluation_seconds"):
            samples = [r[field] for r in rows]
            stats[field] = float(np.mean(samples))
            stats[field + "_std"] = float(np.std(samples, ddof=1)) if len(rows) > 1 else None
        summaries.append(stats)
    return summaries


def run_experiments(output: Path, cfg, reference: Path, *, extended=False):
    output.mkdir(parents=True, exist_ok=True)
    ex = cfg["experiments"]
    ev, seeds = ex["evaluation"], ex["train_seeds"]
    if not reference.exists():
        raise FileNotFoundError("请先用相同地图配置运行 python -m gridworld.run_vi")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("需提供互不重复的训练种子")
    history, final, tables = [], [], {}
    vi_steps = {}
    with np.load(reference, allow_pickle=False) as data:
        for size, layout, experiment, alpha, epsilon in conditions(cfg):
            base = {"size": size, "layout": layout, "experiment": experiment}
            env = GridWorld(size, layout, config=cfg)
            if (size, layout) not in vi_steps:
                vi_steps[size, layout] = {}
                policy = data[f"{layout}_{size}_policy"]
                for is_final, count in [(False, ev["checkpoint_episodes"]), (True, ev["final_episodes"])]:
                    batch = EvaluationBatch(env, seeds, count, final=is_final)
                    for ref in batch.evaluate(policy):
                        vi_steps[size, layout][ref["seed"], is_final] = ref["mean_steps"]
            paired = vi_steps[size, layout]

            for seed in seeds:
                stages = train_stages(env, seed, alpha=alpha, epsilon=epsilon,
                                      extended=extended and experiment == "main")
                for result in stages:
                    curve, confirmed = score_history(result.history, paired[seed, False], ev)
                    row = result.final
                    name = f"{layout}_{size}_a{alpha:g}_e{epsilon:g}_s{seed}_b{row['budget']}"
                    tables[name] = result.q_values
                    final.append({**base, **row, "vi_steps": paired[seed, True],
                                  "confirmed_step": confirmed, "table_key": name})
                # 续跑阶段的历史包含主实验所有检查点，每个检查点仅写一行。
                history.extend({**base, "alpha": alpha, "epsilon": epsilon, **r} for r in curve)
            print(f"{size} {layout}  alpha={alpha}  epsilon={epsilon}  "
                  f"{len(seeds)} seeds  {row['budget']} steps", flush=True)

    _save_csv(output / "history.csv", history)
    _save_csv(output / "final.csv", final)
    _save_csv(output / "summary.csv", summarize(final))
    np.savez_compressed(output / "tables.npz", **tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/tabular"))
    parser.add_argument("--reference", type=Path, default=Path("outputs/vi/reference.npz"))
    parser.add_argument("--extended", action="store_true", help="主实验达到统一预算后继续进行补充实验")
    parser.add_argument("--plot-only", action="store_true", help="只从已有记录重画图表")
    args = parser.parse_args()
    cfg = load_config()
    if not args.plot_only:
        run_experiments(args.output, cfg, args.reference, extended=args.extended)
    from .tabular_plots import make_plots
    start = perf_counter()
    make_plots(args.output, cfg, args.reference)
    print(f"绘图耗时 {perf_counter()-start:.2f} 秒，输出目录 {args.output}")


if __name__ == "__main__":
    main()
