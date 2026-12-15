"""表格型 Q 学习。训练只使用环境交互样本，评估不推进训练回合。"""
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np

from .env import GridWorld
from .evaluation import EvaluationBatch
from .maps import State


def greedy_policy(q_values, goal, *, random_ties=True):
    """由保存的 Q 表重建冻结策略，墙体的动作价值均为 NaN。"""
    mask = q_values == q_values.max(axis=2, keepdims=True)
    mask[goal] = False
    if not random_ties:
        mask &= mask.cumsum(axis=2) == 1
    return mask


class TabularAgent:
    """每个非终点状态对应四个独立的动作价值。"""

    def __init__(self, env: GridWorld, *, alpha=None, epsilon=None):
        g, q = env.config["grid"], env.config["methods"]["q"]
        self.alpha = q["alpha"] if alpha is None else alpha
        self.epsilon = q["epsilon"] if epsilon is None else epsilon
        self.gamma = g["gamma"]
        self.bootstrap_on_truncation = g["bootstrap_on_truncation"]
        self.random_ties = q["random_tie_break"]
        initial = float(q["initial_value"])
        if not (0 < self.alpha <= 1 and 0 <= self.epsilon <= 1):
            raise ValueError("学习率须在 (0, 1] 内，探索率须在 [0, 1] 内")
        if not 0 <= self.gamma < 1 or not isfinite(initial):
            raise ValueError("折扣因子须在 [0, 1) 内，初值须为有限数")
        self.size = env.grid.size
        self.goal = env.grid.goal
        self.table = {s: [initial] * 4 for s in env.grid.moves if s != self.goal}

    def select_action(self, state: State, exploration, ties) -> int:
        """探索时四个动作等概率，贪心时只在最大值之间打破平局。"""
        if exploration.random() < self.epsilon:
            return int(exploration.random() * 4)
        row = self.table[state]
        best = max(row)
        if not self.random_ties or row.count(best) == 1:
            return row.index(best)
        options = [a for a, value in enumerate(row) if value == best]
        return options[int(ties.random() * len(options))]

    def update(self, state, action, reward, next_state, terminated, truncated):
        """更新发出的动作。偏移后的实际方向只影响落点和奖励。"""
        target = reward
        if not terminated and (not truncated or self.bootstrap_on_truncation):
            target += self.gamma * max(self.table[next_state])
        row = self.table[state]
        row[action] += self.alpha * (target - row[action])

    def snapshot(self):
        """生成独立的 Q 数组和冻结贪心策略，沿用价值迭代的格子编码。"""
        values = np.full((self.size, self.size, 4), np.nan)
        for state, row in self.table.items():
            values[state] = row
        values[self.goal] = 0
        return values, greedy_policy(values, self.goal, random_ties=self.random_ties)


@dataclass
class TabularResult:
    q_values: np.ndarray
    policy: np.ndarray
    history: list[dict]
    final: dict


def train_tabular(env: GridWorld, seed: int, *, alpha=None, epsilon=None) -> TabularResult:
    """在统一预算下训练一次。即使中途达标，也完整执行指定预算。"""
    return next(train_stages(env, seed, alpha=alpha, epsilon=epsilon))


def train_stages(env: GridWorld, seed: int, *, alpha=None, epsilon=None,
                 extended=False) -> Iterator[TabularResult]:
    """先输出主实验结果，可选继续同一条训练轨迹，保留预算处独立的快照。"""
    ex = env.config["experiments"]
    budget, checkpoints, ev = ex["budget_steps"], ex["checkpoints"], ex["evaluation"]
    if (type(budget) is not int or budget < 1 or not checkpoints
            or any(type(x) is not int for x in checkpoints)
            or checkpoints != sorted(set(checkpoints))
            or checkpoints[0] != 0 or checkpoints[-1] != budget):
        raise ValueError("检查点须从 0 严格递增至训练预算")
    if ev["epsilon"] != 0:
        raise ValueError("冻结策略的探索率必须为零")
    extra = ex.get("supplementary", {}).get(str(env.grid.size)) if extended else None
    if extra:
        end, interval = extra["budget_steps"], extra["interval"]
        if interval < 1 or end <= budget or (end - budget) % interval:
            raise ValueError("补充实验的检查点须精确覆盖额外预算")
        checkpoints = checkpoints + list(range(budget + interval, end + 1, interval))

    # 训练阶段编号 2，与评估的检查点阶段 0 和最终阶段 1 分开。
    begin = perf_counter()
    agent = TabularAgent(env, alpha=alpha, epsilon=epsilon)
    key = [seed, env.grid.size, 2, *env.grid.layout.encode("utf-8")]
    explore_seed, tie_seed, motion_seed = np.random.SeedSequence(key).spawn(3)
    exploration = np.random.default_rng(explore_seed)
    ties = np.random.default_rng(tie_seed)
    state, _ = env.reset(seed=motion_seed)
    training_seconds = perf_counter() - begin

    checks = EvaluationBatch(env, [seed], ev["checkpoint_episodes"], final=False)
    final_batch = EvaluationBatch(env, [seed], ev["final_episodes"], final=True)
    evaluation_seconds = perf_counter() - begin - training_seconds
    history = []
    steps = completed = goals = 0
    first_goal = None
    for checkpoint in checkpoints:
        start = perf_counter()
        while steps < checkpoint:
            action = agent.select_action(state, exploration, ties)
            dest, reward, done, timeout, _ = env.step(action)
            agent.update(state, action, reward, dest, done, timeout)
            state = dest
            steps += 1
            if done or timeout:
                completed += 1
                if done:
                    goals += 1
                    if first_goal is None:
                        first_goal = steps
                state, _ = env.reset()
        training_seconds += perf_counter() - start

        evaluation_start = perf_counter()
        q_values, policy = agent.snapshot()
        score = checks.evaluate(policy)[0]
        history.append({"step": steps, "train_episodes": completed, "train_goals": goals,
                        "training_seconds": training_seconds, **score})
        if steps not in (budget, checkpoints[-1]):
            evaluation_seconds += perf_counter() - evaluation_start
            continue
        final = final_batch.evaluate(policy)[0]
        evaluation_seconds += perf_counter() - evaluation_start
        final.update(alpha=agent.alpha, epsilon=agent.epsilon, budget=steps,
                     parameters=4 * len(agent.table), first_goal_step=first_goal,
                     train_episodes=completed, train_goals=goals, training_seconds=training_seconds,
                     evaluation_seconds=evaluation_seconds)
        yield TabularResult(q_values, policy, history.copy(), final)
