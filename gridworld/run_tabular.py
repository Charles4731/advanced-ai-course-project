"""表格 Q 学习实验。训练和达标判定分离，参考策略仅参与评估。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import GridWorld
from .q_experiments import conditions, reference_steps, score_history, summarize
from .maps import load_config
from .run_vi import _save_csv
from .tabular import train_stages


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
                policy = data[f"{layout}_{size}_policy"]
                vi_steps[size, layout] = reference_steps(env, policy, ex)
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
