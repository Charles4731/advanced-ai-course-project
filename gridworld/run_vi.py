"""运行全部地图的价值迭代与配对评估。用 python -m gridworld.run_vi 启动。"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import GridWorld
from .evaluation import EvaluationBatch
from .maps import load_config
from .value_iteration import value_iteration


def run_map(env, cfg):
    """只规划一次。计时包含模型构造，不含评估、绘图或文件读写。"""
    ex = cfg["experiments"]
    seeds, ev = ex["train_seeds"], ex["evaluation"]
    if ev["epsilon"] != 0:
        raise ValueError("参考策略评估须关闭探索")
    key = {"size": env.grid.size, "layout": env.grid.layout}
    start = perf_counter()
    result = value_iteration(env, config=cfg)
    planned = perf_counter()
    last = result.history[-1]
    if not result.converged:
        raise RuntimeError(f"{key} 达到 {last.index} 轮上限，未收敛，不能用作参考策略")

    checks = EvaluationBatch(env, seeds, ev["checkpoint_episodes"], final=False)
    history = []
    previous = None
    for h in result.history:
        # 检查点评估复用完全相同的随机数，若策略未变，结果也完全相同。
        if previous is None or not np.array_equal(h.policy, previous):
            scores = checks.evaluate(h.policy)
            previous = h.policy
        for row in scores:
            history.append({**key, "sweep": h.index, "delta": h.delta, "residual": h.residual,
                            "start_value": h.start_value, **row})

    final = EvaluationBatch(env, seeds, ev["final_episodes"], final=True)
    rows = [{**key, **row} for row in final.evaluate(result.policy)]
    summary = {
        **key, "sweeps": last.index, "converged": result.converged,
        "delta": last.delta, "residual": last.residual, "start_value": last.start_value,
        "planning_seconds": planned - start, "evaluation_seconds": perf_counter() - planned,
        "seeds": len(seeds), "episodes": len(seeds) * ev["final_episodes"],
    }
    for field in ("mean_steps", "mean_return", "success_rate"):
        samples = [r[field] for r in rows]
        summary[field] = float(np.mean(samples))
        summary[field + "_std"] = float(np.std(samples, ddof=1)) if len(seeds) > 1 else None
    return result, summary, history, rows


def _save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_all(output: Path, cfg):
    from matplotlib import pyplot as plt
    from .vi_plots import plot_convergence, plot_solution

    output.mkdir(parents=True, exist_ok=True)
    g = cfg["grid"]
    summary, history, final, arrays = [], [], [], {}
    for scale in g["scales"]:
        size = scale * g["base_size"]
        for layout in g["layouts"]:
            name = layout["id"]
            env = GridWorld(size, name, config=cfg)
            result, row, curve, scores = run_map(env, cfg)
            summary.append(row)
            history.extend(curve)
            final.extend(scores)
            for field in ("values", "q_values", "policy"):
                arrays[f"{name}_{size}_{field}"] = getattr(result, field)
            start = perf_counter()
            fig = plot_solution(env.grid, result, g["gamma"])
            fig.savefig(output / f"{name}_{size}.png", dpi=165)
            plt.close(fig)
            row["plot_seconds"] = perf_counter() - start
            print(f"{size:2d} {name:10s} {row['sweeps']:3d} 轮  "
                  f"平均 {row['mean_steps']:.3f} 步  成功率 {row['success_rate']:.1%}  "
                  f"残差 {row['residual']:.2e}", flush=True)

    _save_csv(output / "summary.csv", summary)
    _save_csv(output / "history.csv", history)
    _save_csv(output / "final.csv", final)
    np.savez_compressed(output / "reference.npz", **arrays)
    start = perf_counter()
    fig = plot_convergence(history, cfg)
    fig.savefig(output / "convergence.png", dpi=165)
    plt.close(fig)
    print(f"汇总图耗时 {perf_counter() - start:.3f} 秒，结果保存在 {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/vi"))
    run_all(parser.parse_args().output, load_config())
