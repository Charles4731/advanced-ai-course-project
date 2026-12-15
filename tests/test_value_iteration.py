"""用解析解、逐状态 Bellman 备份和逐回合采样交叉验证规划与评估。"""
import unittest
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np

from gridworld import GridWorld, load_config, shortest_path, value_iteration
from gridworld.evaluation import EvaluationBatch, evaluation_draws
from gridworld.run_vi import run_map
from gridworld.vi_plots import plot_solution


class PlannerTests(unittest.TestCase):
    def test_deterministic_closed_form(self):
        cfg = load_config()
        cfg["grid"].update(intended_probability=1.0, slip_left=0, slip_right=0, gamma=.93)
        env = GridWorld(10, "switchback", config=cfg)
        cfg["grid"]["gamma"] = .5   # 外部修改不应改变已创建环境的折扣因子
        result = value_iteration(env)
        self.assertTrue(result.converged)
        for s in env.grid.moves:
            d = len(shortest_path(env.grid, s)) - 1
            self.assertAlmostEqual(result.values[s], -sum(.93**i for i in range(d)), places=10)
        self.assertEqual(result.values[env.grid.goal], 0)
        self.assertFalse(result.policy[env.grid.goal].any())
        for wall in env.grid.walls:
            self.assertTrue(np.isnan(result.values[wall]))
            self.assertFalse(result.policy[wall].any())

    def test_synchronous_and_capped(self):
        cfg = load_config()
        cfg["methods"]["vi"]["max_sweeps"] = 1
        env = GridWorld()
        result = value_iteration(env, config=cfg)
        self.assertFalse(result.converged)
        self.assertEqual([r.index for r in result.history], [0, 1])
        self.assertEqual(result.history[0].start_value, 0.)
        self.assertEqual(result.history[1].delta, 1.)
        for s in env.grid.moves:
            if s != env.grid.goal:
                self.assertAlmostEqual(result.values[s], -1.)
                self.assertTrue(result.history[0].policy[s].all())
        # 终点左边的格子在完成第一次更新后才能识别出向右更优。
        self.assertEqual(result.policy[0, 8].tolist(), [False, True, False, False])
        with self.assertRaises(RuntimeError):
            run_map(env, cfg)

    def test_bellman_reference_all_maps(self):
        cfg = load_config()
        gamma, tol = cfg["grid"]["gamma"], cfg["methods"]["vi"]["tolerance"]
        for n in (10, 20, 40):
            for layout in ("direct", "offset", "switchback"):
                env = GridWorld(n, layout)
                result = value_iteration(env)
                self.assertTrue(result.converged)
                last = result.history[-1]
                self.assertLess(last.delta, tol)
                self.assertGreaterEqual(result.history[-2].delta, tol)
                self.assertLess(last.residual, tol)
                error = 0.0
                for s in env.grid.moves:
                    if s == env.grid.goal:
                        continue
                    expected = []
                    for a in range(4):
                        q = sum(p * (r if end else r + gamma * result.values[dest])
                                for p, dest, r, end in env.transitions(s, a))
                        expected.append(q)
                        self.assertAlmostEqual(result.q_values[s][a], q, places=10)
                    error = max(error, abs(result.values[s] - max(expected)))
                    self.assertTrue(result.policy[s].any())
                    for a in np.flatnonzero(result.policy[s]):
                        self.assertAlmostEqual(expected[a], max(expected), places=10)
                self.assertAlmostEqual(last.residual, error, places=10)
                self.assertEqual((env.state, env.steps), (env.grid.start, 0))

    def test_goal_bonus_once(self):
        cfg = load_config()
        cfg["grid"].update(intended_probability=1, slip_left=0, slip_right=0,
                           reward_per_move=-2, goal_bonus=6)
        env = GridWorld(config=cfg)
        result = value_iteration(env, config=cfg)
        self.assertEqual(result.values[env.grid.goal], 0)
        self.assertEqual(result.values[0, 8], 4)
        self.assertAlmostEqual(result.values[0, 7], -2 + .99*4)

    def test_invalid_options(self):
        env = GridWorld()
        for key, value in [("tolerance", 0), ("max_sweeps", 0), ("synchronous", False)]:
            cfg = load_config()
            cfg["methods"]["vi"][key] = value
            with self.assertRaises(ValueError):
                value_iteration(env, config=cfg)
        cfg = load_config()
        cfg["grid"]["gamma"] = 1
        with self.assertRaises(ValueError):
            value_iteration(env, config=cfg)


class EvaluationTests(unittest.TestCase):
    def test_vectorized_vs_env_step(self):
        cfg = load_config()
        cfg["grid"].update(intended_probability=.80, slip_left=.15, slip_right=.05)
        env = GridWorld(config=cfg)
        result = value_iteration(env, config=cfg)
        seeds, episodes = [11, 22], 12
        for final in (False, True):
            batch = EvaluationBatch(env, seeds, episodes, final=final)
            for policy in (result.history[0].policy, result.policy):
                steps, success = batch.rollout(policy)
                for i, seed in enumerate(seeds):
                    move, tie = evaluation_draws(env.grid, seed, episodes, env.max_steps, final=final)
                    for j in range(episodes):
                        state, _ = env.reset()
                        for u, v in zip(move[j], tie[j]):
                            options = np.flatnonzero(policy[state])
                            action = options[int(v * len(options))]
                            state, _, done, timeout, _ = env.step(action, draw=u)
                            if done or timeout:
                                break
                        self.assertEqual((steps[i, j], success[i, j]), (env.steps, done))

    def test_independent_final_and_repeatable_evaluation(self):
        env = GridWorld()
        a, b = evaluation_draws(env.grid, 11, 8, 100, final=False)
        c, d = evaluation_draws(env.grid, 11, 8, 100, final=True)
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(b, d))
        batch = EvaluationBatch(env, [11, 22], 8, final=False)
        policy = value_iteration(env).policy
        first = batch.evaluate(policy)
        self.assertEqual(first, batch.evaluate(policy))
        self.assertEqual(first[0]["mean_return"], -first[0]["mean_steps"])
        self.assertEqual(env.steps, 0)
        with self.assertRaises(ValueError):
            batch.evaluate(np.zeros_like(policy))

    def test_timeout_cost_and_final_step(self):
        cfg = load_config()
        cfg["grid"].update(intended_probability=1., slip_left=0, slip_right=0,
                           reward_per_move=-2., goal_bonus=5.)
        env = GridWorld(config=cfg)
        policy = value_iteration(env, config=cfg).policy
        for limit in (23, 24):
            env.max_steps = limit
            batch = EvaluationBatch(env, [11], 5, final=True)
            row = batch.evaluate(policy)[0]
            self.assertEqual(row["success_rate"], float(limit == 24))
            self.assertEqual(row["mean_return"], -46 if limit == 23 else -43)

    def test_map_output_and_plot(self):
        cfg = load_config()
        cfg["experiments"]["evaluation"].update(checkpoint_episodes=4, final_episodes=8)
        env = GridWorld()
        result, summary, history, final = run_map(env, cfg)
        self.assertEqual(len(history), (summary["sweeps"] + 1) * 5)
        self.assertEqual(sum(r["episodes"] for r in final), 40)
        self.assertAlmostEqual(summary["mean_steps"], np.mean([r["mean_steps"] for r in final]))
        fig = plot_solution(env.grid, result, cfg["grid"]["gamma"])
        self.addCleanup(plt.close, fig)
        output = BytesIO()
        fig.savefig(output, format="png", dpi=60)
        self.assertTrue(output.getvalue().startswith(b"\x89PNG"))
