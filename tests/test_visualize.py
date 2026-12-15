import unittest
from io import BytesIO

import matplotlib.pyplot as plt

from gridworld import GridWorld
from gridworld.visualize import bfs_demo, draw_map, plot_example, plot_overview


class FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_seeded_example(self):
        env = GridWorld(10, "offset")
        path, slips = bfs_demo(env, seed=11)
        self.assertEqual((path[0], path[-1]), (env.grid.start, env.grid.goal))
        self.assertEqual((len(path)-1, len(slips)), (27, 3))
        self.assertEqual(sum(path[t] == path[t-1] for t in slips), 1)
        self.assertEqual(bfs_demo(env, seed=11), (path, slips))

    def test_plot_outputs(self):
        for fig, count in [(plot_overview(), 9), (plot_example(40, "switchback"), 2)]:
            self.assertEqual(len(fig.axes), count)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=70)
            self.assertTrue(buf.getvalue().startswith(b"\x89PNG"))

    def test_illegal_trajectory(self):
        fig, ax = plt.subplots()
        grid = GridWorld().grid
        with self.assertRaises(ValueError):
            draw_map(ax, grid, [grid.start, grid.goal])
