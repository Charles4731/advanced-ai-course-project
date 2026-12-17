"""检查共享范围、归一化、参数恢复及与表格法的严格配对。"""
import unittest
from unittest.mock import Mock

import numpy as np

from gridworld import ApproximateAgent, GridWorld, load_config, train_approximate, train_tabular
from gridworld.approximate import approximate_stages
from gridworld.q_experiments import conditions
from gridworld.run_approximate import VARIANTS, _train_one


def example():
    cfg = load_config()
    ex = cfg["experiments"]
    ex.update(budget_steps=2500, checkpoints=[0, 100, 1000, 2500],
              supplementary={"10": {"budget_steps": 4000, "interval": 500}})
    ex["evaluation"].update(checkpoint_episodes=6, final_episodes=10)
    return GridWorld(config=cfg)


class FeatureTests(unittest.TestCase):
    def test_normalized_sharing_for_every_cell(self):
        env = example()
        s = (8, 0)
        for variant in VARIANTS:
            agent = ApproximateAgent(env, variant, alpha=.3)
            agent.update(s, 2, -1, (9, 0), False, False)
            for cell in agent.states:
                shared = int(s == cell)
                if variant in ("full", "spatial"):
                    shared += int(cell[0] // 2 == 4 and cell[1] // 2 == 0)
                if variant in ("full", "walls"):
                    shared += int(env.grid.wall_mask(s) == env.grid.wall_mask(cell))
                expected = -.3 * shared / (3 if variant == "full" else 2)
                values = agent.action_values(cell)
                self.assertAlmostEqual(values[2], expected)
                self.assertEqual((values[0], values[1], values[3]), (0, 0, 0))
            self.assertAlmostEqual(agent.action_values(s)[2], -.3)

    def test_initialization_and_parameter_count(self):
        env = example()
        env.config["methods"]["q"]["initial_value"] = 2.
        for variant in VARIANTS:
            agent = ApproximateAgent(env, variant)
            values, mask = agent.snapshot()
            self.assertFalse(mask[env.grid.goal].any())
            self.assertTrue(np.isnan(values[0, 3]).all())
            np.testing.assert_equal(values[env.grid.goal], 0.)
            for s in agent.states:
                np.testing.assert_allclose(values[s], 2.)
            groups = len(agent.states)
            if variant != "walls":
                groups += len({(r // 2, c // 2) for r, c in agent.states})
            if variant != "spatial":
                groups += len({env.grid.wall_mask(s) for s in agent.states})
            self.assertEqual(agent.parameters, 4 * groups)

    def test_td_target_truncation_and_goal(self):
        env = example()
        agent = ApproximateAgent(env, alpha=1)
        a, b = (0, 7), (0, 8)
        agent.update(b, 1, 3, env.grid.goal, True, False)
        self.assertAlmostEqual(agent.action_values(b)[1], 3.)
        agent.update(a, 1, -1, b, False, True)
        self.assertAlmostEqual(agent.action_values(a)[1], -1 + .99 * 3)
        agent.bootstrap_on_truncation = False
        agent.update(a, 1, -1, b, False, True)
        self.assertAlmostEqual(agent.action_values(a)[1], -1.)

    def test_invalid_or_duplicate_groups(self):
        env = example()
        for bad in ([], ["cell", "cell"], ["dist_to_goal"]):
            env.config["methods"]["q"]["feature_sets"]["full"] = bad
            with self.assertRaises(ValueError):
                ApproximateAgent(env)

    def test_weight_validation(self):
        agent = ApproximateAgent(example())
        for w in (np.array([]), agent.export_weights() + np.nan):
            with self.assertRaises(ValueError):
                agent.load_weights(w)


class LearningTests(unittest.TestCase):
    def test_no_model_queries_and_cell_only_equivalence(self):
        env = example()
        env.transitions = Mock(side_effect=AssertionError("训练不可调用环境的规划模型"))
        baseline = train_tabular(env, 33)
        result = train_approximate(env, 33, variant="tabular")
        np.testing.assert_equal(result.q_values, baseline.q_values)
        np.testing.assert_equal(result.policy, baseline.policy)
        train_approximate(env, 33)
        env.transitions.assert_not_called()

    def test_restore_and_preserve_primary_budget(self):
        env = example()
        for variant in VARIANTS:
            first, last = approximate_stages(env, 11, variant=variant, extended=True)
            again = train_approximate(env, 11, variant=variant)
            np.testing.assert_equal(first.weights, again.weights)
            self.assertEqual(first.final["budget"], 2500)
            self.assertEqual(last.final["budget"], 4000)
            for result in (first, last):
                restored = ApproximateAgent(env, variant)
                restored.load_weights(result.weights)
                q, policy = restored.snapshot()
                np.testing.assert_equal(q, result.q_values)
                np.testing.assert_equal(policy, result.policy)

    def test_checkpoints_do_not_affect_training(self):
        env = example()
        a = train_approximate(env, 55)
        env.config["experiments"]["checkpoints"] = [0, 2500]
        env.config["experiments"]["evaluation"]["checkpoint_episodes"] = 12
        b = train_approximate(env, 55)
        np.testing.assert_equal(a.weights, b.weights)

    def test_sensitivity_only_for_full(self):
        cfg = load_config()
        for variant in VARIANTS:
            cases = list(conditions(cfg, variant))
            self.assertEqual(len(cases), 13 if variant == "full" else 9)
            self.assertEqual(len(cases), len(set(cases)))

    def test_batch_job_preserves_budgets_and_parameter_overrides(self):
        env = example()
        for experiment, alpha, epsilon in [("main", .2, .1), ("alpha", .5, .1),
                                            ("epsilon", .2, .3)]:
            condition = (10, env.grid.layout, experiment, alpha, epsilon)
            history, results = _train_one((env.config, "full", condition, 22, True))
            budgets = [2500, 4000] if experiment == "main" else [2500]
            self.assertEqual([row["budget"] for row, _ in results], budgets)
            self.assertEqual(history[-1]["step"], budgets[-1])
            expected = train_approximate(env, 22, alpha=alpha, epsilon=epsilon)
            np.testing.assert_array_equal(results[0][1], expected.weights)
