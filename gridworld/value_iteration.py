"""已知转移模型下的同步价值迭代。规划不消耗环境交互或评估随机数。"""
from dataclasses import dataclass

import numpy as np

from .env import GridWorld


@dataclass
class Sweep:
    index: int
    delta: float | None     # ||V_k - V_{k-1}||∞，第 0 轮没有前值
    residual: float         # ||T V_k - V_k||∞
    start_value: float
    policy: np.ndarray      # [行, 列, 动作]，True 表示并列最优动作之一


@dataclass
class VIResult:
    values: np.ndarray
    q_values: np.ndarray
    history: list[Sweep]
    converged: bool

    @property
    def policy(self):
        return self.history[-1].policy


def _model(env):
    """每个动作最多有三个落点。仅为非终点构建备份，空间复杂度随可走格数线性增长。"""
    grid = env.grid
    states = [s for s in grid.moves if s != grid.goal]
    next_ids = np.zeros((len(states), 4, 3), dtype=np.intp)
    continuation = np.zeros_like(next_ids, dtype=float)
    rewards = np.zeros((len(states), 4))
    for i, s in enumerate(states):
        for a in range(4):
            for j, transition in enumerate(env.transitions(s, a)):
                p, (r, c), reward, done = transition
                rewards[i, a] += p * reward
                if not done:
                    next_ids[i, a, j] = r * grid.size + c
                    continuation[i, a, j] = p
    return tuple(np.asarray(states).T), next_ids, continuation, rewards


def value_iteration(env: GridWorld, *, config=None) -> VIResult:
    """从 V₀ = 0 出发。返回的 Q 和贪心策略都基于最后一次更新后的 V。"""
    cfg = env.config if config is None else config
    vi, gamma = cfg["methods"]["vi"], cfg["grid"]["gamma"]
    tol, limit = vi["tolerance"], vi["max_sweeps"]
    if not vi["synchronous"] or not 0 <= gamma < 1:
        raise ValueError("需要同步迭代，且折扣因子必须在 [0, 1) 内")
    if type(limit) is not int or limit < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("迭代上限须为正整数，收敛阈值须为正的有限数")

    cells, dest, weights, rewards = _model(env)
    n = env.grid.size
    values = np.zeros((n, n))
    history = []
    delta = None
    for k in range(limit + 1):
        # 先用同一份 V_k 求出整张图的 T V_k，再决定是否整体更新。
        q = rewards + gamma * np.sum(weights * values.ravel()[dest], axis=2)
        best = q.max(axis=1)
        residual = float(np.max(np.abs(best - values[cells])))
        mask = np.zeros((n, n, 4), dtype=bool)
        mask[cells] = best[:, None] - q <= 1e-12
        history.append(Sweep(k, delta, residual, float(values[env.grid.start]), mask))
        converged = delta is not None and delta < tol
        if converged or k == limit:
            break
        values[cells] = best
        delta = residual

    q_values = np.full((n, n, 4), np.nan)
    q_values[cells] = q
    q_values[env.grid.goal] = 0.0
    values[np.isnan(q_values[:, :, 0])] = np.nan
    return VIResult(values, q_values, history, converged)
