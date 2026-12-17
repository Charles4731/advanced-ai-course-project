"""稀疏线性近似 Q 学习。每组特征只激活一个与动作对应的权重。"""
from math import sqrt

import numpy as np

from .env import GridWorld
from .q_learning import QAgent, QLearningResult, train_stages


class ApproximateAgent(QAgent):
    def __init__(self, env: GridWorld, variant="full", *, alpha=None, epsilon=None):
        super().__init__(env, alpha=alpha, epsilon=epsilon)
        cfg = env.config["methods"]["q"]
        groups = cfg["feature_sets"].get(variant, [])
        side = cfg["block_side"]
        if (not groups or len(set(groups)) != len(groups)
                or not set(groups) <= {"cell", "block", "mask"}):
            raise ValueError("特征组为空、重复或未知")
        if cfg["normalize"] != "l2" or type(side) is not int or side < 1:
            raise ValueError("需要 L2 归一化和正整数区域边长")
        self.scale = 1.0 / sqrt(len(groups))
        self.groups = tuple(groups)
        self.indices = {}
        # 按行列顺序确定编号。不同组分开编号，排除墙体和终点。
        labels = {}
        for state in self.states:
            r, c = state
            features = {"cell": state, "block": (r // side, c // side)}
            if "mask" in groups:
                features["mask"] = env.grid.wall_mask(state)
            self.indices[state] = tuple(labels.setdefault((g, features[g]), len(labels))
                                        for g in groups)
        self.parameters = 4 * len(labels)
        self.weights = [[self.initial * self.scale] * 4 for _ in labels]

    def action_values(self, state):
        # 只读取当前状态激活的 1 至 3 行，避免构造大型稠密特征向量。
        a = b = c = d = 0.
        for i in self.indices[state]:
            x, y, z, w = self.weights[i]
            a += x
            b += y
            c += z
            d += w
        s = self.scale
        return a*s, b*s, c*s, d*s

    def update(self, state, action, reward, next_state, terminated, truncated):
        target = self.target(reward, next_state, terminated, truncated)
        indices = self.indices[state]
        current = 0.
        for i in indices:
            current += self.weights[i][action]
        delta = target - current * self.scale
        increment = self.alpha * delta * self.scale
        for i in indices:
            self.weights[i][action] += increment

    def export_weights(self):
        return np.asarray(self.weights, dtype=float)

    def load_weights(self, weights):
        array = np.asarray(weights, dtype=float)
        if array.shape != (self.parameters // 4, 4) or not np.isfinite(array).all():
            raise ValueError("权重维度不匹配或包含非有限数")
        self.weights = array.tolist()


def approximate_stages(env: GridWorld, seed: int, *, variant="full", alpha=None,
                       epsilon=None, extended=False):
    def create_agent(world):
        return ApproximateAgent(world, variant, alpha=alpha, epsilon=epsilon)

    return train_stages(env, seed, create_agent, extended=extended)


def train_approximate(env: GridWorld, seed: int, *, variant="full", alpha=None,
                      epsilon=None) -> QLearningResult:
    """在统一预算下训练，返回最终权重、动作价值、贪心策略和评估记录。"""
    return next(approximate_stages(env, seed, variant=variant, alpha=alpha, epsilon=epsilon))
