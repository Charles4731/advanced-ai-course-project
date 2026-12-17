"""单进程交替复测各方法的耗时，核对最终参数，不改写原实验。"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from . import GridWorld, load_config, train_approximate, train_tabular, value_iteration
from .q_experiments import conditions
from .run_vi import _save_csv


def records(root, filename):
    for folder in ("tabular", "approximate"):
        with (root / folder / filename).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                yield {"variant": row.get("variant", "tabular"), **row}


def benchmark(root, cfg):
    """单次 VI 计模型构建和规划，Q 学习计初始化和交互，均排除评估与文件读写。"""
    ex = cfg["experiments"]
    budget = ex["budget_steps"]
    methods = ("vi", "tabular", "full", "spatial", "walls")
    saved = {(int(r["size"]), r["layout"], int(r["seed"]), r["variant"]): r
             for r in records(root, "final.csv")
             if r["experiment"] == "main" and int(r["budget"]) == budget}
    rows = []
    with (np.load(root / "vi/reference.npz", allow_pickle=False) as vi,
          np.load(root / "tabular/tables.npz", allow_pickle=False) as tables,
          np.load(root / "approximate/weights.npz", allow_pickle=False) as weights):
        for size, layout, kind, *_ in conditions(cfg):
            if kind != "main":
                continue
            for i, seed in enumerate(ex["train_seeds"]):
                # 循环轮换执行顺序，五轮中每种方法各占一次首位。
                j = i % len(methods)
                for method in methods[j:] + methods[:j]:
                    env = GridWorld(size, layout, config=cfg)
                    if method == "vi":
                        start = perf_counter()
                        sol = value_iteration(env)
                        seconds = perf_counter() - start
                        np.testing.assert_array_equal(sol.values, vi[f"{layout}_{size}_values"])
                        steps, sweeps = None, sol.history[-1].index
                    else:
                        r = saved[size, layout, seed, method]
                        if method == "tabular":
                            result = train_tabular(env, seed)
                            np.testing.assert_array_equal(result.q_values, tables[r["table_key"]])
                        else:
                            result = train_approximate(env, seed, variant=method)
                            np.testing.assert_array_equal(result.weights, weights[r["weight_key"]])
                        seconds = result.final["training_seconds"]
                        steps, sweeps = budget, None
                    rows.append(dict(size=size, layout=layout, method=method, repeat=i+1,
                                     seed=seed if method != "vi" else None, steps=steps,
                                     sweeps=sweeps, seconds=seconds))
            print(f"{size} {layout}  已核对 {len(rows)} 次计时", flush=True)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    _save_csv(out / "timing.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    benchmark(parser.parse_args().root, load_config())
