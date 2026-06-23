# MPC-Guided BC-PPO 规则

## 目录定位

- `pure_mpc_baseline/` 是冻结的 teacher / baseline 控制器，也是专家数据来源。
- `mpc_guided_drl/` 是现有 residual RL 主线，核心思想是直接在 pure MPC 主链之上叠加 residual PPO，它不是显式模仿学习分支。
- `mpc_guided_bc_ppo/` 是新的实验分支，目标是补齐“模仿学习 + DRL”这一环，采用 `BC warm start + PPO fine-tune` 路线。
- 除非用户后续明确要求，否则不要修改、重写或复制 `pure_mpc_baseline/` 中已有实现。
- 除非用户明确要求，否则不要回写修改 `mpc_guided_drl/`，新实验应优先在 `mpc_guided_bc_ppo/` 内推进。

## 新分支目标

`mpc_guided_bc_ppo/` 当前的研究定位固定为三步：

1. 用 `pure_mpc_baseline/` 生成专家轨迹与专家状态动作数据。
2. 用行为克隆 BC 学习一个 residual policy，作为热启动初值。
3. 在 BC 初始化权重基础上继续做 PPO 微调。

也就是说，本分支的最终训练目标不是“从随机初始化直接做 residual PPO”，而是“先模仿，再强化”。

## 控制链约束

必须始终保持以下控制链不被替代：

`gait_scheduler -> foot_trajectory -> preview_controller -> robot_kinematics -> stabilizer -> residual policy`

最终关节命令保持为：

`q_final = q_mpc_stabilized + delta_q_policy`

其中：

- `q_mpc_stabilized` 来自 pure MPC 主链。
- `delta_q_policy` 在当前阶段可以理解为 residual policy 输出。
- 在新分支里，这个 residual policy 的训练来源将被重新定义为 “BC 初始化 + PPO 微调”。

## 明确禁止

- 不允许直接让策略替代 `gait_scheduler`。
- 不允许直接让策略替代 `preview_controller`。
- 不允许直接让策略替代 `robot_kinematics`。
- 不允许绕过 pure MPC baseline，直接把学习器当作完整 walking controller。
- 不允许把新分支重新描述成“纯 residual PPO 主线”；这会和 `mpc_guided_drl/` 的职责重叠。

## 当前代码边界

- 现有 `residual_env.py`、`observation_builder.py`、`action_wrapper.py`、`reward_design.py`、`residual_config.py` 先保留，不删除。
- 在训练逻辑正式改造前，可以继续复用当前 residual 环境接口与 PPO 相关脚本作为新分支起点。
- 当前文档允许把这些文件视为“后续 BC + PPO 共用基础设施”。
- 在没有用户明确要求前，不要提前改训练逻辑。

## 工程原则

- 优先复用 `pure_mpc_baseline/` 中已验证的控制链和参考轨迹生成逻辑。
- 新增内容应围绕专家数据采集、BC 数据集构建、BC 预训练、PPO 微调展开。
- 文档、命名和实验说明应显式区分：
  - `mpc_guided_drl/`：residual RL 主线，非显式模仿学习。
  - `mpc_guided_bc_ppo/`：BC warm start + PPO fine-tune 分支。
- 在 BC 训练模块尚未落地前，说明文档要清楚标注“目录定位已切换，训练实现待后续补齐”。
