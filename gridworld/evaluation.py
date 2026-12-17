"""在固定的偏移与并列选择随机流上评估冻结策略，可供各算法配对比较。"""
import numpy as np

from .env import GridWorld


def evaluation_draws(grid, seed, episodes, horizon, *, final):
    """同一地图、种子及阶段总是复用相同的随机流。回合提前结束不改变后续抽样。"""
    key = [seed, grid.size, int(final), *grid.layout.encode("utf-8")]
    motion, ties = np.random.SeedSequence(key).spawn(2)
    shape = (episodes, horizon)
    return (np.random.default_rng(motion).random(shape),
            np.random.default_rng(ties).random(shape))


def replay_episode(env: GridWorld, policy, seed, *, episode=0, final=True):
    """重放同种子、同阶段的一回合，返回包括起点及原地停留的完整坐标序列。"""
    if episode < 0:
        raise ValueError("回合索引不能为负数")
    motion, ties = evaluation_draws(env.grid, seed, episode + 1, env.max_steps, final=final)
    return _path(env, policy, motion[episode], ties[episode])


def replay_paths(env: GridWorld, policy, seed, episodes, *, final=True):
    """逐回合重放同一个评估批次的轨迹。一次生成随机数，提前结束不改变下一回合。"""
    if episodes < 1:
        raise ValueError("至少需有一个评估回合")
    motion, ties = evaluation_draws(env.grid, seed, episodes, env.max_steps, final=final)
    for u, v in zip(motion, ties):
        yield _path(env, policy, u, v)


def _path(env, policy, motion, ties):
    state, _ = env.reset()
    path = [state]
    for u, v in zip(motion, ties):
        options = np.flatnonzero(policy[state])
        action = options[int(v * len(options))]
        state, _, done, timeout, _ = env.step(action, draw=u)
        path.append(state)
        if done or timeout:
            break
    return path


class EvaluationBatch:
    """向量化运行一批回合。第一个维度按种子分组，评估中不修改 env。"""

    def __init__(self, env: GridWorld, seeds, episodes: int, *, final: bool):
        self.seeds = tuple(seeds)
        if not self.seeds or episodes < 1:
            raise ValueError("评估需要至少一个种子和一个回合")
        self.episodes = episodes
        n = env.grid.size
        self.shape = (n, n, 4)
        self.reward = env.reward_per_move
        self.bonus = env.goal_bonus
        self.start = np.ravel_multi_index(env.grid.start, (n, n))
        self.goal = np.ravel_multi_index(env.grid.goal, (n, n))
        self.dest = np.zeros((n*n, 4), dtype=np.intp)
        self.active = np.zeros(n*n, dtype=bool)
        for (r, c), moves in env.grid.moves.items():
            self.dest[r*n+c] = [x*n+y for x, y in moves]
            self.active[r*n+c] = True
        self.active[self.goal] = False
        self.dest[self.goal] = self.goal

        draws = [evaluation_draws(env.grid, seed, episodes, env.max_steps, final=final)
                 for seed in self.seeds]
        u = np.concatenate([d[0] for d in draws]).T
        forward_end, left_end = env.turn_thresholds
        self.turns = np.where(u < forward_end, 0, np.where(u < left_end, -1, 1)).astype(np.int8)
        self.ties = np.concatenate([d[1] for d in draws]).T.copy()

    def rollout(self, policy: np.ndarray):
        """输入布尔动作掩码，按动作编号在并列项中均匀采样，返回步数及成功标志。"""
        if policy.shape != self.shape or policy.dtype != bool:
            raise ValueError("策略须为形状 (N, N, 4) 的布尔数组")
        mask = policy.reshape(-1, 4)
        count = mask.sum(axis=1)
        if not count[self.active].all():
            raise ValueError("每个非终点可通行格都需要有可选动作")
        order = np.argsort(~mask, axis=1, stable=True)
        pos = np.full(self.turns.shape[1], self.start, dtype=np.intp)
        steps = np.zeros_like(pos)
        for turn, tie in zip(self.turns, self.ties):
            steps += pos != self.goal
            choice = (tie * count[pos]).astype(np.intp)
            action = order[pos, choice]
            pos = self.dest[pos, (action + turn) % 4]
            if np.all(pos == self.goal):
                break
        steps = steps.reshape(len(self.seeds), self.episodes)
        success = (pos == self.goal).reshape(steps.shape)
        return steps, success

    def evaluate(self, policy: np.ndarray) -> list[dict]:
        """回报不折扣，超时按完整步数计入均值。"""
        steps, success = self.rollout(policy)
        returns = steps * self.reward + success * self.bonus
        return [
            {"seed": seed, "episodes": self.episodes,
             "mean_steps": float(steps[i].mean()), "mean_return": float(returns[i].mean()),
             "success_rate": float(success[i].mean())}
            for i, seed in enumerate(self.seeds)
        ]
