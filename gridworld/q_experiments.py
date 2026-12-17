"""两种 Q 学习共用的实验条件、达标判定和统计方式。"""
from collections import defaultdict

import numpy as np

from .evaluation import EvaluationBatch


def conditions(cfg, method="tabular"):
    """主实验和单因素实验共享默认组合，避免重复训练。"""
    grid = cfg["grid"]
    q = cfg["methods"]["q"]
    for scale in grid["scales"]:
        for layout in grid["layouts"]:
            yield grid["base_size"] * scale, layout["id"], "main", q["alpha"], q["epsilon"]
    vary = cfg["experiments"]["sensitivity"]
    if method in vary["methods"]:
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


def reference_steps(env, policy, ex):
    """用相同的种子、回合和阶段重新评估参考策略。"""
    scores = {}
    ev = ex["evaluation"]
    for final, count in [(False, ev["checkpoint_episodes"]), (True, ev["final_episodes"])]:
        batch = EvaluationBatch(env, ex["train_seeds"], count, final=final)
        for row in batch.evaluate(policy):
            scores[row["seed"], final] = row["mean_steps"]
    return scores
