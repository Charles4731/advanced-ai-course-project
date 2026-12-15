# 高级人工智能大作业

选题三 · 从 Value Iteration 到 Approximate Q-learning

计划在 Gridworld 中比较价值迭代、表格 Q 学习和近似 Q 学习，研究状态空间扩大时，各种方法的学习效率与最终表现如何变化。

## 准备实验环境

在 Linux 实验机的仓库根目录执行以下命令。实验使用 Python 3.14，绘图采用无界面的 Agg 后端。

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export MPLBACKEND=Agg
```

## 实验设计

- 在不同规模的地图上比较平均回报、成功率、收敛速度和运行时间。
- 对 Q 学习方法分别改变探索率和学习率，使用多个随机种子重复实验。
- 价值迭代使用已知转移模型，按规划轮次记录进度。两种 Q 学习方法按环境交互步数记录进度，三种方法使用相同的评估条件。

实验记录和图表保存在 `outputs/` 下，默认不纳入版本控制。
