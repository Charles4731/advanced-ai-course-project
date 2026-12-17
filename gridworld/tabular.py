"""表格型 Q 学习，每个非终点状态对应四个独立的动作价值。"""
from .env import GridWorld
from .q_learning import QAgent, QLearningResult as TabularResult, greedy_policy
from .q_learning import train_stages as _train_stages


class TabularAgent(QAgent):
    def __init__(self, env: GridWorld, *, alpha=None, epsilon=None):
        super().__init__(env, alpha=alpha, epsilon=epsilon)
        self.table = {s: [self.initial] * 4 for s in self.states}
        self.parameters = 4 * len(self.table)

    def action_values(self, state):
        return self.table[state]

    def update(self, state, action, reward, next_state, terminated, truncated):
        """更新发出的动作。偏移后的实际方向只影响落点和奖励。"""
        target = self.target(reward, next_state, terminated, truncated)
        row = self.table[state]
        row[action] += self.alpha * (target - row[action])


def train_tabular(env: GridWorld, seed: int, *, alpha=None, epsilon=None) -> TabularResult:
    """在统一预算下训练一次。即使中途达标，也完整执行指定预算。"""
    return next(train_stages(env, seed, alpha=alpha, epsilon=epsilon))


def train_stages(env: GridWorld, seed: int, *, alpha=None, epsilon=None, extended=False):
    def create_agent(world):
        return TabularAgent(world, alpha=alpha, epsilon=epsilon)

    return _train_stages(env, seed, create_agent, extended=extended)
