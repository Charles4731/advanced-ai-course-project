"""线性近似 Q 学习、特征消融与超参数实验。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .approximate import approximate_stages
from .env import GridWorld
from .maps import load_config
from .q_experiments import conditions, reference_steps, score_history, summarize
from .run_vi import _save_csv

VARIANTS = ("full", "spatial", "walls")


def _train_one(args):
    cfg, variant, condition, seed, extended = args
    size, layout, experiment, alpha, epsilon = condition
    env = GridWorld(size, layout, config=cfg)
    stages = approximate_stages(env, seed, variant=variant, alpha=alpha, epsilon=epsilon,
                                extended=extended and experiment == "main")
    outcomes = []
    for result in stages:
        outcomes.append((result.final, result.weights))
    return result.history, outcomes


def run_experiments(output, cfg, reference, *, extended=False, workers=1):
    ex = cfg["experiments"]
    seeds = ex["train_seeds"]
    if workers < 1 or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("进程数必须为正，训练种子须非空且互不重复")
    jobs = [(cfg, variant, case, seed, extended)
            for variant in VARIANTS for case in conditions(cfg, variant) for seed in seeds]
    # 优先提交长任务，不同进程各自创建环境和随机流，不共享学习参数。
    jobs.sort(key=lambda job: -job[2][0])
    paired = {}
    with np.load(reference, allow_pickle=False) as data:
        for size, layout, *_ in conditions(cfg, "full"):
            if (size, layout) not in paired:
                env = GridWorld(size, layout, config=cfg)
                policy = data[f"{layout}_{size}_policy"]
                paired[size, layout] = reference_steps(env, policy, ex)

    history, final, weights = [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (job, result) in enumerate(zip(jobs, pool.map(_train_one, jobs)), 1):
            _, variant, (size, layout, experiment, alpha, epsilon), seed, _ = job
            base = {"variant": variant, "size": size, "layout": layout, "experiment": experiment}
            curve, outcomes = result
            ref = paired[size, layout]
            scored, _ = score_history(curve, ref[seed, False], ex["evaluation"])
            history.extend({**base, "alpha": alpha, "epsilon": epsilon, **r} for r in scored)
            for row, params in outcomes:
                budget = row["budget"]
                name = f"{variant}_{layout}_{size}_a{alpha:g}_e{epsilon:g}_s{seed}_b{budget}"
                weights[name] = params
                # 后续预算中的达标记录不能影响 30 万步时的判定。
                prefix = [r for r in curve if r["step"] <= budget]
                _, confirmed = score_history(prefix, ref[seed, False], ex["evaluation"])
                final.append({**base, **row, "vi_steps": ref[seed, True],
                              "confirmed_step": confirmed, "weight_key": name})
            if i % len(seeds) == 0:
                print(f"{i}/{len(jobs)}  {variant}  {size} {layout}  {experiment}  "
                      f"alpha={alpha:g} epsilon={epsilon:g}", flush=True)

    summary = []
    for variant in VARIANTS:
        rows = [r for r in final if r["variant"] == variant]
        summary.extend({"variant": variant, **s} for s in summarize(rows))
    output.mkdir(parents=True, exist_ok=True)
    _save_csv(output / "history.csv", history)
    _save_csv(output / "final.csv", final)
    _save_csv(output / "summary.csv", summary)
    np.savez_compressed(output / "weights.npz", **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=1, help="并行训练独立种子的进程数")
    parser.add_argument("--extended", action="store_true", help="主实验与消融按尺寸延长训练")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    reference = args.root / "vi" / "reference.npz"
    if not args.plot_only and not reference.is_file():
        parser.error("请先用相同配置运行 python -m gridworld.run_vi")
    if not args.train_only:
        required = ["summary.csv", "history.csv", "final.csv", "tables.npz"]
        if not all((args.root / "tabular" / name).is_file() for name in required):
            parser.error("绘制对照图需要表格法结果，请先运行 python -m gridworld.run_tabular，"
                         "或用 --train-only 单独训练近似法")
    start = perf_counter()
    if not args.plot_only:
        run_experiments(args.root / "approximate", cfg, reference,
                        extended=args.extended, workers=args.workers)
        print(f"训练、评估和写入耗时 {perf_counter()-start:.2f} 秒")
    if not args.train_only:
        from .approximate_plots import make_plots
        start = perf_counter()
        make_plots(args.root, cfg)
        print(f"绘图与比较耗时 {perf_counter()-start:.2f} 秒")


if __name__ == "__main__":
    main()
