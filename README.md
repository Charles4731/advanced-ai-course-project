# 高级人工智能大作业

选题三 · 从 Value Iteration 到 Approximate Q-learning

在静态迷宫中比较价值迭代、表格 Q 学习和近似 Q 学习，研究地图变大时，共享区域和墙面特征能否减少找到好路径所需的交互步数。

已实现 Gridworld、价值迭代、表格 Q 学习和线性近似 Q 学习，完成九张地图的配对评估、特征消融与参数对照。详见[实验结果分析](docs/实验结果分析.md)、[实验方案](docs/实验方案.md)和[配置文件](configs/gridworld.json)。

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

## 价值迭代

运行 `python -m gridworld.run_vi` 可依次规划九张地图，并将结果写入 `outputs/vi/`。重复运行更新同名文件。规划使用已知转移概率，时间统计包含转移模型构造与同步更新，分别记录评估和绘图耗时。

每轮从上一轮完整的价值表出发，对每个动作按落点概率求期望，再取最高值。终点价值固定为 0。设第 k 轮后的价值为 Vₖ，T 表示一次 Bellman 最优备份。

- `delta` 是 Vₖ 与 Vₖ₋₁ 在所有可行状态上的最大绝对差。默认在它首次低于 10⁻⁸ 时停止，第 0 轮留空。
- `residual` 是 T Vₖ 与 Vₖ 的最大绝对差。它也等于下一轮的 `delta`。达到轮数上限且未收敛时，批量实验会报错，避免使用未收敛的参考策略。
- 第 k 轮评估使用从 Vₖ 提取的贪心策略。动作价值相差不超过 10⁻¹² 时视为并列，在并列动作中均匀抽取。价值表按 γ = 0.99 折扣，评估回报不折扣。

```python
from gridworld import GridWorld, value_iteration
from gridworld.evaluation import EvaluationBatch

env = GridWorld(10, "offset")
solution = value_iteration(env)
print(solution.converged, solution.history[-1].index, solution.values[env.grid.start])
batch = EvaluationBatch(env, [11, 22, 33, 44, 55], episodes=200, final=True)
print(batch.evaluate(solution.policy))
```

每张图只需规划一次。检查点复用相同的偏移和并列选择随机数，策略未变时可直接复用评估值。最终评估用另一组独立随机数。后续比较 Q 学习时，应使用相同地图、种子、阶段和回合数构造 `EvaluationBatch`。环境交互与规划轮数分开计量。

| 文件 | 用途 |
|---|---|
| `summary.csv` | 每张图的停止轮数、残差、各阶段耗时，以及五个种子的最终均值与样本标准差 |
| `history.csv` | 从第 0 轮开始，逐轮逐种子记录价值变化、起点价值和 100 回合的表现 |
| `final.csv` | 每图每种子独立评估 200 回合，记录平均步数、未折扣平均回报和成功率 |
| `reference.npz` | 每张图最终的 V、Q 和布尔动作掩码，例如 `offset_10_values`、`offset_10_q_values`、`offset_10_policy`。墙体的 V、Q 为 NaN，墙体和终点没有可选动作 |
| `convergence.png` | 比较九张地图的最大价值变化、平均回报与成功率 |
| `offset_10.png` 等 | 各地图的状态价值热力图和策略方向图。并列最优时显示多个箭头 |

## 表格型 Q 学习

在同一配置下先运行价值迭代，生成 `outputs/vi/reference.npz`。实验程序只用参考策略计算评估基准，智能体通过 `env.step` 采样学习。运行以下命令可复现主实验、参数对照和补充实验。

```bash
python -m gridworld.run_vi
python -m gridworld.run_tabular --extended
```

省略 `--extended` 仅运行 30 万步预算。默认更新 `outputs/tabular/` 内的同名结果，使用 `--output` 可指定其他目录。已有结果可用 `python -m gridworld.run_tabular --plot-only` 重新绘图。

单张地图训练无需准备价值迭代文件。

```python
from gridworld import GridWorld, train_tabular

env = GridWorld(20, "offset")
result = train_tabular(env, seed=11, alpha=0.2, epsilon=0.1)
print(result.final)
print(result.q_values[env.grid.start])
```

智能体用 ε 贪心选择动作，更新发出的动作对应的 Q 值。偏移只改变实际落点。超时保留落点价值，真正抵达终点时只使用即时奖励。探索、并列选择、运动偏移分别使用独立随机流。训练耗时包含初始化和交互更新，评估计时包含策略快照与冻结评估。

每个条件使用 5 个训练种子。主实验覆盖全部 9 张地图。参数对照只在 20×20 错位图改变学习率或探索率，复用默认组合。补充实验从同一条训练轨迹继续，20×20 训练至 60 万步，40×40 训练至 400 万步。比较不同算法时先筛选相同预算。

| 文件 | 用途 |
|---|---|
| `summary.csv` | 按地图、参数、预算汇总全部种子的均值、样本标准差、达标种子数和达标者的确认步数中位数 |
| `history.csv` | 每个检查点冻结评估 100 回合。补充实验紧接主实验，主实验数据取 step ≤ 300000 |
| `final.csv` | 每个预算终点独立评估 200 回合。首次训练到达与连续三次达标分别记为 first_goal_step 和 confirmed_step，未达到则留空 |
| `tables.npz` | 按 final.csv 中的 table_key 读取预算终点的 Q 表。形状为 N × N × 4，墙体为 NaN，终点为 0 |
| `learning.png`、`sensitivity.png` | 规模、布局及超参数对学习曲线的影响。虚线标出同种子下价值迭代的参考回报 |
| `routes.png` | 最大回折图上第一个种子的首个最终评估回合。不同策略使用相同的逐步随机数 |

## 线性近似 Q 学习

每个位置和动作保留独立权重。可以额外共享同一 2×2 区域或四邻阻挡模式下的同一动作权重。选择 `spatial` 仅加区域，`walls` 仅加墙面，默认的 `full` 同时加入两组。用 `tabular` 只保留位置项，可核对线性实现是否复现表格法。

启用 k 组特征时，Q 值等于 k 个激活权重之和除以 √k。每次更新只给当前动作的这 k 个权重各加 αδ/√k，其中 δ 是与表格法相同的时序差分误差。于是当前状态动作的 Q 值改变 αδ，另一个状态若与它共享 m 组特征，同一动作的 Q 值改变 mαδ/k。

```python
from gridworld import ApproximateAgent, GridWorld, train_approximate

env = GridWorld(20, "switchback")
result = train_approximate(env, seed=11, variant="spatial")
print(result.final)
agent = ApproximateAgent(env, "spatial")
agent.load_weights(result.weights)
print(agent.action_values(env.grid.start))
```

从空的输出目录开始，可依次执行以下三条命令。已有相同配置的价值迭代和表格法结果时，只需执行最后一条。

```bash
python -m gridworld.run_vi
python -m gridworld.run_tabular --extended
python -m gridworld.run_approximate --extended --workers 6
```

`--workers` 指定独立训练任务的并行进程数，默认为 1。省略 `--extended` 只训练至 30 万步。可用 `--train-only` 跳过绘图和表格法对照，仍需 VI 参考策略。用 `python -m gridworld.run_approximate --plot-only` 从已有记录重建对照表和图。可用 `--root` 指定包含 `vi/`、`tabular/`、`approximate/` 的根目录，默认是 `outputs/`。

| `outputs/approximate/` 下的文件 | 用途 |
|---|---|
| `history.csv`、`final.csv`、`summary.csv` | 与表格法采用相同统计口径，额外用 variant 区分特征组合。参数对照只跑完整近似法 |
| `weights.npz` | 用 final.csv 中的 weight_key 取出权重矩阵。每行是一个已使用的特征，每列是一个动作。恢复时使用相同地图、特征组合和配置 |
| `comparison.csv` | 合并表格法与三种近似法的默认参数结果，按地图和各方法共同完成的预算分组 |
| `learning.png`、`ablation.png` | 四组学习曲线、统一预算的成功率和各尺寸最长共同预算内的达标统计 |
| `routes.png`、`sensitivity.png` | 最大回折图同一回合的四条路径，以及完整近似法的探索率和学习率对照 |

## 结果分析与计时

在同一配置下完成 VI 及两种 Q 学习的 `--extended` 实验后，在实验机运行以下命令。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridworld.benchmark
python -m gridworld.analyze
```

第一条命令用单进程轮换顺序，重新计时 45 次 VI 规划和 180 次统一预算训练。每次将价值表、Q 表或权重与原有存档逐项核对，不改写原实验。第二条命令按地图和种子对齐两种预算下的记录，重放最大回折图的 4,000 个独立终评回合。只需分析现有结果时，可单独运行第二条命令。缺少计时文件时，分析表的 `serial_seconds` 留空。

| `outputs/analysis/` 下的文件 | 用途 |
|---|---|
| `timing.csv` | 每次串行计时。VI 重复规划相同地图，Q 学习按原来的五个种子分别训练 |
| `paired.csv` | 180 条默认参数训练轨迹。记录首次到达、连续达标、相对表格法的先后关系和最后十个检查点的达标次数 |
| `summary.csv` | 分地图汇总。primary 字段对应 30 万步，budget 和 mean_return 等字段对应最长预算，serial_seconds 对应 VI 规划或 30 万步训练的中位用时 |
| `paths.csv` | 每组每种子的过门回合数、成功回合数、步数、受阻步数和重访步数 |
| `milestones.png`、`visits.png` | 最大回折图上各个种子的学习进度对照，以及每个格子的到访回合比例 |

在本地备齐图表后，可用 PowerShell 7 运行 `./docs/render-analysis.ps1`，将分析稿和六张图合成 `outputs/analysis/index.html`，可离线打开。正文对应本次记录，脚本只负责排版，重新训练后需要核对正文数字。

## 实验设计

- 在不同规模的地图上比较平均回报、成功率、收敛速度和运行时间。
- 对 Q 学习方法分别改变探索率和学习率，使用多个随机种子重复实验。
- 价值迭代使用已知转移模型，按规划轮次记录进度。两种 Q 学习方法按环境交互步数记录进度，三种方法使用相同的评估条件。

实验记录和图表保存在 `outputs/` 下，默认不纳入版本控制。源码在原文件上维护，按通过验证的关键节点提交，不另存历史副本。
