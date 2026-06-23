# mpc_guided_bc_ppo 使用说明

## 1. 目录定位

`mpc_guided_bc_ppo` 是毕业设计第三阶段的新实验分支，用于补齐“模仿学习 + DRL”这一环。它和现有 `mpc_guided_drl` 的定位不同：

- `mpc_guided_drl`
  - residual RL 主线
  - 直接在 pure MPC 主链之上做 residual PPO
  - 不属于显式模仿学习分支
- `mpc_guided_bc_ppo`
  - BC warm start + PPO fine-tune 分支
  - 先利用 pure MPC 生成专家数据
  - 再用行为克隆 BC 做热启动
  - 最后在 BC 权重基础上做 PPO 微调

当前这个新分支的文档定位已经切换到上述路线，但训练代码暂时仍沿用现有 residual PPO 起点，后续再逐步补上专家数据采集、BC 数据集和 BC 预训练逻辑。

## 2. 目标训练流程

新分支的标准流程定义为：

```text
pure MPC teacher
-> generate expert dataset
-> behavior cloning warm start
-> PPO fine-tune
-> evaluate / replay / benchmark
```

控制结构仍然保持 residual 形式：

```text
q_final = q_mpc_stabilized + delta_q_policy
```

其中：

- `q_mpc_stabilized` 来自 `pure_mpc_baseline`
- `delta_q_policy` 是学习策略输出
- 在新分支中，学习策略的来源不再被定义为“纯 PPO 从零开始”，而是“BC 初始化后再用 PPO 微调”

## 3. 与旧分支的关系

为了避免混淆，这里明确区分两条线：

### 3.1 `mpc_guided_drl`

- 这是 residual RL 主线。
- 核心目的是在 pure MPC 稳定控制链后叠加一个 residual policy。
- 训练方式以 PPO 为主。
- 它不是显式模仿学习，不强调专家数据集和行为克隆预训练。

### 3.2 `mpc_guided_bc_ppo`

- 这是新的补充分支。
- 目标是把“专家示范 -> 行为克隆 -> 强化微调”完整接上。
- 这样在论文结构上，可以更清楚地回答“是否先通过模仿学习缩短探索，再通过 DRL 提升性能”这一问题。

## 4. 当前保留的基础设施

虽然目录定位已经改为 BC + PPO，但当前仍保留现有 residual 基础模块，不删除：

- `action_wrapper.py`
- `observation_builder.py`
- `reward_design.py`
- `residual_config.py`
- `residual_env.py`
- `evaluate_residual_ppo.py`
- `train_residual_ppo.py`
- `run_trained_policy.py`
- `inspect_checkpoint.py`

这些文件目前可视为新分支的共用底座，用于承载后续三个阶段：

1. 专家数据采集
2. BC 预训练
3. PPO 微调

也就是说，当前保留 residual 环境、observation、action、reward 相关实现，是为了后续继续复用，而不是因为本分支仍然被定义成“纯 residual PPO 分支”。

## 5. 当前文件作用

### 5.1 规则与边界

#### `mpc_guided_bc_ppo/AGENTS.md`

作用：

- 约束新分支的研究定位
- 明确 `mpc_guided_drl` 是 residual RL 主线
- 明确 `mpc_guided_bc_ppo` 是 BC warm start + PPO fine-tune 分支

### 5.2 residual 共用模块

#### `mpc_guided_bc_ppo/residual_config.py`

作用：

- 管理当前 residual 环境、动作、观测、奖励和训练相关参数
- 后续也可扩展用于专家数据采样与 BC 训练配置

#### `mpc_guided_bc_ppo/action_wrapper.py`

作用：

- 将策略输出映射为 residual 关节修正
- 对 residual 动作做限幅与平滑
- 后续 BC 与 PPO 可共用同一动作接口

#### `mpc_guided_bc_ppo/observation_builder.py`

作用：

- 构建状态观测
- 后续专家数据采集、BC 训练与 PPO 微调都可共用观测定义

#### `mpc_guided_bc_ppo/reward_design.py`

作用：

- 当前为 PPO 阶段提供奖励设计
- BC 阶段不直接依赖 reward，但 PPO 微调阶段仍需要保留该模块

#### `mpc_guided_bc_ppo/residual_env.py`

作用：

- 提供 residual 控制实验环境
- 保持 pure MPC 主链 + residual policy 的控制形式

控制顺序仍为：

```text
gait_scheduler
-> foot_trajectory
-> preview_controller
-> robot_kinematics
-> stabilizer
-> residual policy
```

### 5.3 当前已有训练与分析脚本

#### `mpc_guided_bc_ppo/train_residual_ppo.py`

当前作用：

- 作为现阶段保留下来的 PPO 训练起点
- 暂时仍是 residual PPO 训练脚本

后续定位：

- 承接 BC 热启动后的 PPO fine-tune
- 也可能拆分为单独的 BC 训练脚本和 PPO 微调脚本

#### `mpc_guided_bc_ppo/evaluate_residual_ppo.py`

作用：

- 做 residual 环境正确性验证
- 在 BC 与 PPO 训练逻辑改造前，用于继续验证环境链路是否稳定

#### `mpc_guided_bc_ppo/run_trained_policy.py`

作用：

- 回放训练后的策略
- 后续可用于回放 BC 初始化策略或 PPO 微调后策略

#### `mpc_guided_bc_ppo/inspect_checkpoint.py`

作用：

- 查看 checkpoint 元信息
- 后续若新增 BC checkpoint，也可以扩展为统一检查入口

## 6. 新分支建议实验阶段

### 阶段 A：专家数据采集

目标：

- 使用 `pure_mpc_baseline` 作为 teacher
- 在稳定步行场景下采集状态、参考轨迹、teacher 动作或 teacher 残差标签

建议产物：

- 专家轨迹数据文件
- 数据集说明文档
- 训练 / 验证划分

### 阶段 B：行为克隆 BC 热启动

目标：

- 使用专家数据训练一个初始策略
- 让策略在进入强化学习前具备合理的初始动作分布

建议结果：

- BC 预训练权重
- 训练 / 验证损失曲线
- 若干回放结果

### 阶段 C：PPO 微调

目标：

- 以 BC 权重为初始化
- 在 residual 环境中继续用 PPO 提升鲁棒性、稳定性和抗扰恢复能力

建议结果：

- PPO fine-tune checkpoint
- deterministic / stochastic 评估结果
- 与 pure MPC、旧分支 residual PPO 的对比数据

## 7. 当前可继续使用的命令

注意：下面命令当前只是“保留可用的已有脚本”，并不代表本分支的最终训练路线已经完成 BC 接入。

### 7.1 环境正确性验证

```powershell
python mpc_guided_bc_ppo/evaluate_residual_ppo.py
python mpc_guided_bc_ppo/evaluate_residual_ppo.py --max-steps 200
python mpc_guided_bc_ppo/evaluate_residual_ppo.py --max-steps 200 --random
```

### 7.2 当前保留的 PPO 训练入口

```powershell
python mpc_guided_bc_ppo/train_residual_ppo.py --total-timesteps 20000 --save-path mpc_guided_bc_ppo/checkpoints/residual_ppo_run2.pt
```

解释：

- 该脚本现在仍是 residual PPO 训练脚本
- 在目录定位上，应把它理解为“未来 PPO fine-tune 阶段的占位起点”
- 本轮调整中不修改训练逻辑

### 7.3 checkpoint 检查与回放

```powershell
python mpc_guided_bc_ppo/inspect_checkpoint.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run2_best_deterministic.pt
python mpc_guided_bc_ppo/run_trained_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run2_best_deterministic.pt --render
```

## 8. 推荐论文叙述方式

如果需要在论文中描述两条路线，可以这样区分：

- `mpc_guided_drl`
  - 代表“pure MPC + residual RL”的主线方案
- `mpc_guided_bc_ppo`
  - 代表“pure MPC expert data + BC warm start + PPO fine-tune”的增强方案

这样写的好处是：

- 研究路线更完整
- 可以自然解释为什么要引入模仿学习
- 可以比较“直接 RL”与“先模仿后强化”两种训练范式的差异

## 9. 当前状态说明

截至当前版本：

- 分支定位已经改为 BC warm start + PPO fine-tune
- 文档已经明确区分旧分支与新分支
- residual 环境与相关基础文件先保留
- 训练逻辑暂未改造，仍以现有 residual PPO 代码为起点

后续如果继续推进，优先建议新增以下能力：

1. 专家数据采样脚本
2. BC 数据集定义与加载器
3. BC 训练脚本
4. 从 BC 权重恢复并继续 PPO 微调的训练入口

## 10. 推荐执行顺序

下面给出 `mpc_guided_bc_ppo` 分支的最小推荐执行顺序。说明：

- 第 1、4、5 步对应当前已经落地的脚本。
- 第 2、3 步是 BC 阶段的推荐命令入口，建议后续按该命名补齐实现。

### 10.1 采集专家数据

```powershell
python mpc_guided_bc_ppo/collect_mpc_expert_dataset.py --num-episodes 10 --max-steps 400 --output-path mpc_guided_bc_ppo/datasets/mpc_expert_dataset.npz
```

### 10.2 训练 BC

```powershell
python mpc_guided_bc_ppo/train_bc_policy.py --dataset-path mpc_guided_bc_ppo/datasets/mpc_expert_dataset.npz --save-path mpc_guided_bc_ppo/checkpoints/bc_policy.pt
```

### 10.3 回放 BC policy

```powershell
python mpc_guided_bc_ppo/run_bc_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/bc_policy.pt --render --max-steps 200
```

### 10.4 BC 初始化后做 PPO 微调

```powershell
python mpc_guided_bc_ppo/train_bc_ppo_finetune.py --bc-checkpoint mpc_guided_bc_ppo/checkpoints/bc_policy.pt --total-timesteps 20000 --save-path mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune.pt
```

### 10.5 回放 BC+PPO policy

```powershell
python mpc_guided_bc_ppo/run_bc_ppo_policy.py --checkpoint mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune_best_deterministic.pt --render --max-steps 200
```
