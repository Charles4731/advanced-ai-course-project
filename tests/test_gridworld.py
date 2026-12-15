"""检查地图、交互与规划模型的一致性，不运行训练。"""
import unittest
from collections import defaultdict

import numpy as np

from gridworld import GridWorld, Transition, build_map, load_config, shortest_path


DISTANCES = {
    "direct": (18, 38, 78),
    "offset": (24, 48, 96),
    "switchback": (32, 64, 128),
}


class MapTests(unittest.TestCase):
    def test_all_maps(self):
        for name, lengths in DISTANCES.items():
            base = build_map(10, name)
            for k, distance in zip((1, 2, 4), lengths):
                n = 10 * k
                with self.subTest(layout=name, size=n):
                    grid = build_map(n, name)
                    self.assertEqual(grid.start, (n-1, 0))
                    self.assertEqual(grid.goal, (0, n-1))
                    self.assertEqual(len(grid.moves), 84*k*k)
                    self.assertEqual(len(grid.walls), 16*k*k)
                    for r in range(n):
                        for c in range(n):
                            self.assertEqual((r, c) in grid.walls, (r//k, c//k) in base.walls)
                    path = shortest_path(grid)
                    self.assertEqual((path[0], path[-1]), (grid.start, grid.goal))
                    self.assertEqual(len(path)-1, distance)
                    for (r, c), (x, y) in zip(path, path[1:]):
                        self.assertNotIn((x, y), grid.walls)
                        self.assertEqual(abs(r-x) + abs(c-y), 1)

    def test_mask_and_doors(self):
        grid = build_map(10, "offset")
        self.assertEqual(grid.wall_mask(grid.start), 0b1100)
        self.assertEqual(grid.wall_mask((4, 2)), 0b0010)
        self.assertEqual(grid.wall_mask((3, 2)), 0)
        self.assertEqual(grid.moves[4, 2][1], (4, 2))
        self.assertEqual(grid.moves[3, 2][1], (3, 3))

    def test_invalid_maps(self):
        for size, layout in [(15, "direct"), (10, "other"), (30, "offset")]:
            with self.assertRaises(ValueError):
                build_map(size, layout)
        cfg = load_config()
        cfg["grid"]["layouts"][0]["gap_starts"][0] = 9
        with self.assertRaises(ValueError):
            build_map(10, "direct", config=cfg)


class EnvironmentTests(unittest.TestCase):
    def test_all_state_action_pairs(self):
        # 分别强制触发三种实际朝向，与规划接口的合并概率逐项核对。
        for layout in DISTANCES:
            for n in (10, 20, 40):
                env = GridWorld(n, layout)
                for s in env.grid.moves:
                    for a in range(4):
                        model = env.transitions(s, a)
                        self.assertAlmostEqual(sum(t.probability for t in model), 1)
                        self.assertEqual(len(model), len({t.state for t in model}))
                        if s == env.grid.goal:
                            self.assertEqual(model, (Transition(1, s, 0, True),))
                            continue
                        expected = defaultdict(float)
                        for draw, delta, p in [(0.0, 0, .9), (.90, -1, .05), (.95, 1, .05)]:
                            env.state, env.steps = s, 0
                            dest, reward, done, timeout, info = env.step(a, draw=draw)
                            self.assertEqual(info["actual_action"], (a + delta) % 4)
                            self.assertEqual(info["blocked"], dest == s)
                            self.assertEqual(info["slipped"], delta != 0)
                            self.assertEqual((reward, done, timeout), (-1, dest == env.grid.goal, False))
                            expected[dest, reward, done] += p
                        self.assertEqual({t[1:]: t.probability for t in model}, expected)

    def test_corner_merges_collisions(self):
        env = GridWorld()
        probs = {t.state: t.probability for t in env.transitions((9, 0), 2)}
        self.assertAlmostEqual(probs[9, 0], .95)
        self.assertAlmostEqual(probs[9, 1], .05)
        self.assertEqual(env.steps, 0)

    def test_exact_deadline_is_success(self):
        env = GridWorld()
        path = shortest_path(env.grid)
        for _ in range(env.max_steps - len(path) + 1):
            env.step(2, draw=0.0)
        for dest in path[1:]:
            a = env.grid.moves[env.state].index(dest)
            result = env.step(a, draw=0.0)
        self.assertEqual(result[:4], (env.grid.goal, -1, True, False))
        self.assertEqual(env.steps, 100)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_timeout_and_reset(self):
        env = GridWorld()
        for _ in range(99):
            self.assertEqual(env.step(2, draw=0)[:4], ((9, 0), -1, False, False))
        self.assertEqual(env.step(0, draw=0)[:4], ((8, 0), -1, False, True))
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(env.reset(), (env.grid.start, {}))
        self.assertEqual(env.steps, 0)

    def test_random_stream(self):
        env = GridWorld(seed=123)
        expected = [env.step(2) for _ in range(60)]
        env.reset(seed=123)
        env.step(2, draw=.92)
        env.reset()
        env.transitions(env.state, 1)
        self.assertEqual([env.step(2) for _ in range(60)], expected)
        self.assertTrue(any(e[-1]["slipped"] for e in expected))

    def test_configured_motion_and_rewards(self):
        cfg = load_config()
        cfg["grid"].update(intended_probability=0.6, slip_left=0.1, slip_right=0.3,
                           reward_per_move=-2, goal_bonus=5)
        env = GridWorld(config=cfg)
        self.assertEqual(env.step(np.int64(0), draw=.65)[0], (9, 0))
        self.assertEqual(env.step(0, draw=.80)[0], (9, 1))
        env.state = (0, 8)
        self.assertIn(Transition(.6, (0, 9), 3, True), env.transitions(env.state, 1))
        self.assertEqual(env.step(1, draw=0)[:4], ((0, 9), 3, True, False))
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_invalid_inputs(self):
        env = GridWorld()
        for a in (-1, 4, True, 1.5, "up"):
            with self.assertRaises(ValueError):
                env.step(a)
        for u in (-.1, 1, float("nan")):
            with self.assertRaises(ValueError):
                env.step(1, draw=u)
        with self.assertRaises(ValueError):
            env.transitions((0, 3), 1)
        self.assertEqual(env.steps, 0)
        cfg = load_config()
        cfg["grid"]["slip_left"] = .25
        with self.assertRaises(ValueError):
            GridWorld(config=cfg)
