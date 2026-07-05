# DQN Deep Q-Learning 实验

本项目实现了一个基于 PyTorch 的 DQN 算法，并在 CartPole 控制任务上进行训练与评估。为避免额外依赖，代码内置了 CartPole 环境动力学，不需要安装 Gym。

## 文件说明

- `dqn_cartpole.py`：DQN 训练与评估主程序
- `requirements.txt`：运行依赖
- `results/training_curve.png`：训练奖励曲线
- `results/training_metrics.csv`：每轮 reward 和 loss 记录
- `results/dqn_cartpole_model.pt`：训练后的模型参数
- `report/hw4_2453736_周力扬_DQN实验报告.pptx`：实验报告 PPT

## 运行环境

建议使用 Python 3.10 及以上版本。

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
python dqn_cartpole.py --episodes 250 --output-dir results
```

为了快速复现实验，也可以运行较少轮数：

```bash
python dqn_cartpole.py --episodes 80 --output-dir results --cpu
```

训练结束后会生成：

- `results/dqn_cartpole_model.pt`
- `results/training_metrics.csv`
- `results/training_curve.png`

## 评估模型

```bash
python dqn_cartpole.py --mode eval --model-path results/dqn_cartpole_model.pt --eval-episodes 10
```

本次作业生成报告时使用 80 轮训练作为示例，评估 5 次平均回报为 `240.8`。由于 DQN 训练包含随机探索，重复运行时结果会有小幅波动。

## 算法简介

DQN 使用神经网络近似动作价值函数 Q(s, a)，通过经验回放降低样本相关性，并使用目标网络稳定 TD 目标。训练时智能体以 epsilon-greedy 策略选择动作，在环境中采样转移 `(s, a, r, s', done)`，再从经验池中随机采样小批量数据更新网络。

核心更新目标为：

```text
y = r + gamma * max_a' Q_target(s', a')
```

损失函数采用 Huber Loss：

```text
L = SmoothL1Loss(Q_policy(s, a), y)
```

