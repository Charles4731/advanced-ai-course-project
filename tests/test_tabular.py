"""表格型 Q 学习的更新语义、实验隔离和预算检查。"""
import unittest
from unittest.mock import Mock

import numpy as np

from gridworld import GridWorld, TabularAgent, load_config, train_tabular
from gridworld.evaluation import EvaluationBatch, replay_episode
from gridworld.run_tabular import conditions, score_history, summarize
from gridworld.tabular import train_stages


def small_env():
    cfg = load_config()
    ex = cfg["experiments"]
    ex.update(budget_steps=2000, checkpoints=[0, 500, 1000, 2000],
              supplementary={"10": {"budget_steps": 4000, "interval": 500}})
    ex["evaluation"].update(checkpoint_episodes=5, final_episodes=9)
    return GridWorld(config=cfg)


class AgentTests(unittest.TestCase):
    def test_one_step_and_self_loop(self):
        env = small_env()
        a = TabularAgent(env)
        s, next_s = (9, 0), (8, 0)
        a.table[next_s] = [0., 2., 1., -4.]
        a.update(s, 0, -1, next_s, False, False)
        self.assertAlmostEqual(a.table[s][0], .2 * (-1 + .99 * 2))
        self.assertEqual(a.table[s][1:], [0., 0., 0.])
        prior = a.table[s][0]
        a.update(s, 0, -1, s, False, False)
        self.assertAlmostEqual(a.table[s][0], prior + .2 * (-1 + .99 * prior - prior))

    def test_terminal_and_timeout(self):
        env = small_env()
        a = TabularAgent(env, alpha=1.)
        s = env.grid.start
        dest = (8, 0)
        a.table[dest] = [1., 2., 3., 4.]
        a.update(s, 0, -1, dest, False, True)
        self.assertAlmostEqual(a.table[s][0], -1 + .99 * 4)
        a.update((0, 8), 1, -1, env.grid.goal, True, False)
        self.assertEqual(a.table[0, 8][1], -1)
        self.assertNotIn(env.grid.goal, a.table)
        a.bootstrap_on_truncation = False
        a.update(s, 0, -1, dest, False, True)
        self.assertEqual(a.table[s][0], -1)

    def test_greedy_ties_exploration_and_snapshot(self):
        env = small_env()
        agent = TabularAgent(env, epsilon=0.)
        s = env.grid.start
        agent.table[s] = [-1., 1., 0., 1.]
        e, t = np.random.default_rng(10), np.random.default_rng(12)
        counts = np.bincount([agent.select_action(s, e, t) for _ in range(4000)], minlength=4)
        self.assertEqual(counts[0] + counts[2], 0)
        self.assertLess(abs(counts[1] - 2000), 150)
        values, mask = agent.snapshot()
        self.assertEqual(mask[s].tolist(), [False, True, False, True])
        self.assertFalse(mask[env.grid.goal].any())
        self.assertTrue(np.isnan(values[0, 3]).all())
        agent.epsilon = 1.
        counts = np.bincount([agent.select_action(s, e, t) for _ in range(4000)], minlength=4)
        self.assertLess(np.max(np.abs(counts - 1000)), 150)
        agent.random_ties = False
        self.assertEqual(agent.snapshot()[1][s].tolist(), [False, True, False, False])

    def test_invalid_config(self):
        env = small_env()
        for alpha, epsilon in [(0, .1), (1.1, .1), (.2, -.1), (.2, np.nan)]:
            with self.assertRaises(ValueError):
                TabularAgent(env, alpha=alpha, epsilon=epsilon)
        for bad in ([0, 500], [0, 1000, 500, 2000], [0, 0, 2000]):
            env.config["experiments"]["checkpoints"] = bad
            with self.assertRaises(ValueError):
                train_tabular(env, 11)


class TrainingTests(unittest.TestCase):
    def test_only_sampled_actions_and_exact_budget(self):
        env = small_env()
        env.config["experiments"].update(budget_steps=1, checkpoints=[0, 1])
        env.transitions = Mock(side_effect=AssertionError("禁止查询规划模型"))
        original = env.step
        env.step = Mock(side_effect=lambda a: original(a, draw=.93))
        result = train_tabular(env, 11)
        env.step.assert_called_once()
        action = env.step.call_args.args[0]
        initial = result.q_values[env.grid.start]
        self.assertEqual(initial[action], -.2)
        self.assertEqual(initial[(action - 1) % 4], 0.)
        self.assertEqual(result.final["train_episodes"], 0)
        self.assertIsNone(result.final["first_goal_step"])

    def test_checkpoint_rng_isolation(self):
        env = small_env()
        first = train_tabular(env, 33)
        ex = env.config["experiments"]
        ex["checkpoints"] = [0, 2000]
        ex["evaluation"]["checkpoint_episodes"] = 30
        second = train_tabular(env, 33)
        np.testing.assert_equal(first.q_values, second.q_values)
        self.assertFalse(np.array_equal(first.q_values, train_tabular(env, 44).q_values, equal_nan=True))
        score = EvaluationBatch(env, [33], 9, final=True).evaluate(first.policy)[0]
        for key in score:
            self.assertEqual(first.final[key], score[key])

    def test_extra_budget_matches_uninterrupted_run(self):
        env = small_env()
        main, extra = list(train_stages(env, 11, extended=True))
        np.testing.assert_equal(main.q_values, train_tabular(env, 11).q_values)
        self.assertEqual(len(main.history), 4)
        self.assertEqual(extra.history[-1]["step"], 4000)
        env.config["experiments"].update(budget_steps=4000, checkpoints=[0, 4000])
        np.testing.assert_equal(extra.q_values, train_tabular(env, 11).q_values)

    def test_replayed_trajectories_match_evaluation(self):
        env = small_env()
        policy = train_tabular(env, 11).policy
        for final in (False, True):
            steps, successes = EvaluationBatch(env, [11], 5, final=final).rollout(policy)
            for j in range(5):
                path = replay_episode(env, policy, 11, episode=j, final=final)
                self.assertEqual(len(path) - 1, steps[0, j])
                self.assertEqual(path[-1] == env.grid.goal, successes[0, j])

    def test_threshold_and_missing_seeds(self):
        ev = load_config()["experiments"]["evaluation"]
        curve = [{"step": i, "success_rate": p, "mean_steps": length}
                 for i, (p, length) in enumerate([(.9, 12), (.9, 13), (.8, 12), (.9, 12),
                                                   (1., 11), (.9, 10), (1., 10), (.2, 20)])]
        _, confirmed = score_history(curve, 10, ev)
        self.assertEqual(confirmed, 5)
        self.assertIsNone(score_history(curve[:5], 10, ev)[1])
        base = dict(size=10, layout="offset", experiment="main", alpha=.2, epsilon=.1,
                    episodes=200, parameters=332, budget=100, mean_steps=30, mean_return=-30,
                    vi_steps=27, training_seconds=2, evaluation_seconds=1)
        stats = summarize([{**base, "confirmed_step": 5, "success_rate": 1.},
                           {**base, "confirmed_step": None, "success_rate": 0.}])[0]
        self.assertEqual(stats["confirmed_count"], 1)
        self.assertEqual(stats["median_confirmed_step"], 5)
        self.assertEqual(stats["success_rate"], .5)

    def test_sensitivity_reuses_defaults(self):
        runs = list(conditions(load_config()))
        self.assertEqual(sum(r[2] == "main" for r in runs), 9)
        self.assertEqual(len(runs), 13)
        self.assertEqual(len({(n, name, a, e) for n, name, _, a, e in runs}), 13)
