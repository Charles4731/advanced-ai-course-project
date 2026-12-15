"""带侧向偏移的 Gridworld。交互采样与规划模型共享同一份运动规则。"""
from copy import deepcopy
from math import isclose, isfinite
from typing import NamedTuple

import numpy as np

from .maps import ACTIONS, State, build_map, load_config


class Transition(NamedTuple):
    probability: float
    state: State
    reward: float
    terminated: bool


def _check_action(action: int) -> int:
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < 4:
        raise ValueError("动作应为 0、1、2 或 3")
    return int(action)


class GridWorld:
    """动作 0/1/2/3 表示上/右/下/左。每个实例独立维护偏移随机流。"""

    def __init__(self, size=10, layout="offset", *, seed=None, config=None):
        self.config = load_config() if config is None else deepcopy(config)
        self.grid = build_map(size, layout, config=self.config)
        g = self.config["grid"]
        if tuple(g["actions"]) != ACTIONS or g["blocked"] != "stay":
            raise ValueError("当前仅支持顺时针四向动作和受阻停留")
        p = (g["intended_probability"], g["slip_left"], g["slip_right"])
        if not all(0 <= x <= 1 for x in p) or not isclose(sum(p), 1, rel_tol=0, abs_tol=1e-12):
            raise ValueError("偏移概率必须非负且总和为 1")
        self.probabilities = p
        # 直接用 1 - pr 避免 0.9 + 0.05 的舍入误差把 0.95 分给左偏。
        self.turn_thresholds = (p[0], 1 - p[2])
        self.max_steps = size * g["max_steps_per_side"]
        if type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError("回合上限必须是正整数")
        self.reward_per_move = float(g["reward_per_move"])
        self.goal_bonus = float(g["goal_bonus"])
        if not all(map(isfinite, (self.reward_per_move, self.goal_bonus))):
            raise ValueError("奖励必须为有限数")
        self._moves = self.grid.moves
        self._goal = self.grid.goal
        self._directions = tuple((a, (a - 1) % 4, (a + 1) % 4) for a in range(4))
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, *, seed=None) -> tuple[State, dict]:
        """传入种子时才重置随机流，普通回合重启保留流的位置。"""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.state = self.grid.start
        self.steps = 0
        return self.state, {}

    def _reward(self, dest: State) -> float:
        return self.reward_per_move + (self.goal_bonus if dest == self._goal else 0.0)

    def transitions(self, state: State, action: int) -> tuple[Transition, ...]:
        """不改变回合或随机流。合并相同落点，终点为零奖励吸收态。"""
        action = _check_action(action)
        if state not in self._moves:
            raise ValueError("状态必须是可通行格")
        if state == self._goal:
            return (Transition(1.0, state, 0.0, True),)
        masses = {}
        for direction, p in zip(self._directions[action], self.probabilities):
            if p:
                dest = self._moves[state][direction]
                masses[dest] = masses.get(dest, 0.0) + p
        return tuple(Transition(p, s, self._reward(s), s == self._goal)
                     for s, p in masses.items())

    def step(self, action: int, *, draw: float | None = None) -> tuple[State, float, bool, bool, dict]:
        """返回 (落点, 奖励, 抵达终点, 超时, 信息)。可传入配对评估的 [0,1) 随机数。"""
        if self.state == self._goal or self.steps >= self.max_steps:
            raise RuntimeError("当前回合已结束，请先 reset()")
        action = _check_action(action)
        if draw is None:
            draw = self._rng.random()
        elif not 0 <= draw < 1:
            raise ValueError("draw 必须在 [0, 1) 内")
        straight, left, right = self._directions[action]
        forward_end, left_end = self.turn_thresholds
        actual = straight if draw < forward_end else left if draw < left_end else right
        old = self.state
        self.state = self._moves[old][actual]
        self.steps += 1
        terminated = self.state == self._goal
        truncated = self.steps >= self.max_steps and not terminated
        info = {"actual_action": actual, "slipped": actual != action, "blocked": self.state == old}
        return self.state, self._reward(self.state), terminated, truncated, info
