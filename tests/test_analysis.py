"""核对分析中的删失、门槛、到访计数和随机数配对。"""
import unittest

import numpy as np

from gridworld import GridWorld
from gridworld.analyze import _outcome, _visit_stats
from gridworld.evaluation import EvaluationBatch, replay_episode, replay_paths


class AnalysisTests(unittest.TestCase):
    def test_pairing_handles_missing_values(self):
        self.assertEqual(_outcome("300000", "90000"), "earlier")
        self.assertEqual(_outcome("100000", "150000"), "later")
        self.assertEqual(_outcome("50000", "50000"), "equal")
        self.assertEqual(_outcome("50000", ""), "unconfirmed")
        self.assertEqual(_outcome("", "50000"), "only_candidate")
        self.assertEqual(_outcome("", ""), "neither")

    def test_gate_crossing_and_distinct_visits(self):
        env = GridWorld(10, "direct")
        # 第一条轨迹反复移动，进入第一扇门但未走出。第二条走到了门右侧。
        paths = [[(9, 0), (9, 0), (9, 1), (9, 0), (9, 1), (9, 2), (9, 3)],
                 [(9, c) for c in range(5)]]
        visits, r = _visit_stats(paths, env)
        self.assertEqual(visits[9, 0], 2)
        self.assertEqual(visits[9, 1], 2)
        self.assertEqual(r["first_gate"], 1)
        self.assertEqual(r["second_gate"], 0)
        self.assertEqual(r["blocked"], 1)
        self.assertEqual(r["revisits"], 3)
        self.assertEqual(r["steps"], 10)

    def test_full_paths_reproduce_evaluation(self):
        env = GridWorld(10, "direct")
        mask = np.zeros((10, 10, 4), dtype=bool)
        for r, c in env.grid.moves:
            mask[r, c, 1 if c < 5 or r == 0 else 0] = True
        mask[9, 0, 0] = True
        traces = list(replay_paths(env, mask, 33, 12))
        expected, goals = EvaluationBatch(env, [33], 12, final=True).rollout(mask)
        self.assertEqual(traces[7], replay_episode(env, mask, 33, episode=7))
        np.testing.assert_array_equal([len(p)-1 for p in traces], expected[0])
        visits, r = _visit_stats(traces, env)
        self.assertEqual(r["successes"], goals.sum())
        self.assertEqual(visits[env.grid.goal], goals.sum())
        self.assertGreater(r["second_gate"], 0)
        self.assertGreaterEqual(r["first_gate"], r["second_gate"])
