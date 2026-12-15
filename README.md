# 高级人工智能大作业

选题三 · 从 Value Iteration 到 Approximate Q-learning

在静态迷宫中比较价值迭代、表格 Q 学习和近似 Q 学习，研究地图变大时，共享区域和墙面特征能否减少找到好路径所需的交互步数。

已实现地图生成、环境交互、转移模型与轨迹绘图。算法训练和正式评估尚未开始。实验条件见[实验方案](docs/实验方案.md)和[配置文件](configs/gridworld.json)。

## 准备实验环境

在 Linux 实验机的仓库根目录执行以下命令。实验使用 Python 3.14，绘图采用无界面的 Agg 后端。

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export MPLBACKEND=Agg
```

中文绘图优先使用 Noto Sans CJK SC，也支持微软雅黑、苹方和黑体。

## 检查环境与生成图表

```bash
python -m unittest discover -s tests -v
python -m gridworld.visualize --size 10 --layout offset --seed 11
```

默认写入 `outputs/gridworld/`。重复运行会更新同名图表。可用 `--output` 指定其他目录。

- `overview.png` 展示 10×10、20×20、40×40 三种规模和顺向（`direct`）、错位（`offset`）、回折（`switchback`）三种布局。
- `example.png` 对照无偏移最短路和一次带偏移的移动过程。演示中每一步都从实际位置重新用 BFS 选路，圆环表示偏移后的落点，叉号表示受阻停留。BFS 仅用于校验和演示。

## 在代码中使用

```python
from gridworld import GridWorld

env = GridWorld(size=10, layout="offset", seed=11)
state, _ = env.reset()
outcomes = env.transitions(state, 0)
next_state, reward, terminated, truncated, info = env.step(0)
print(state, outcomes, next_state, reward, info)
```

- **地图**　`build_map(size, layout)` 可单独生成地图。`grid.moves` 的键是全部可通行坐标，值是按上、右、下、左排列的四个几何落点。`grid.wall_mask(state)` 的低四位按同样顺序标记阻挡。
- **交互**　行列从 0 开始，动作编号 0、1、2、3 分别代表上、右、下、左。每步返回落点、奖励、到达终点标志、超时标志和包含实际方向、是否偏移、是否受阻的字典。两种结束情况都需重启回合，只有抵达终点时后续价值为零。
- **复现**　`reset()` 保留随机流位置，`reset(seed=11)` 重置随机流。`step(action, draw=u)` 可复用指定的 [0, 1) 随机数进行配对评估，不消耗环境随机流。
- **规划**　`transitions(state, action)` 给出合并相同落点后的概率、坐标、奖励和终点标志。该查询不推进回合，终点是零奖励吸收态。时间上限只作用于交互和评估。
- **绘图**　`gridworld.visualize.draw_map(ax, grid, path, slips=...)` 把逐步坐标叠加在 Matplotlib 坐标轴上。路径包含初始位置，受阻时重复坐标，偏移步号从 1 开始。省略路径可绘制空白地图。

## 实验设计

- 在不同规模的地图上比较平均回报、成功率、收敛速度和运行时间。
- 对 Q 学习方法分别改变探索率和学习率，使用多个随机种子重复实验。
- 价值迭代使用已知转移模型，按规划轮次记录进度。两种 Q 学习方法按环境交互步数记录进度，三种方法使用相同的评估条件。

实验记录和图表保存在 `outputs/` 下，默认不纳入版本控制。源码在原文件上维护，按通过验证的关键节点提交，不另存历史副本。
