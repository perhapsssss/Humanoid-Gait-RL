# MPC-Guided DRL 规则

## 角色分工

- `pure_mpc_baseline/` 是冻结的 teacher / baseline 控制器。
- `mpc_guided_drl/` 只允许在冻结的 pure MPC 主链之上增加 residual RL。
- 除非用户在后续步骤中明确改变规则，否则不允许修改、重写或复制 `pure_mpc_baseline/` 中的已有实现。

## 控制顺序

必须始终保持以下控制链：

`gait_scheduler -> foot_trajectory -> preview_controller -> robot_kinematics -> stabilizer -> residual RL`

最终关节命令必须满足：

`q_final = q_mpc_stabilized + delta_q_rl`

也就是说，只有 pure MPC baseline 已经生成稳定化后的关节目标之后，Residual RL 才能叠加小残差。

## 禁止替代项

- 不允许 RL 直接替代 `gait_scheduler`。
- 不允许 RL 直接替代 `preview_controller`。
- 不允许 RL 直接替代 `robot_kinematics`。
- 不允许 RL 从零直接生成 gait phase、footstep 或 CoM preview 轨迹。
- 不允许 RL 绕过 pure MPC baseline，直接充当主 walking controller。

## 第三阶段第一版范围

- 只做平地。
- 只做 residual RL。
- 训练算法以 PPO 为目标。
- 动作维度固定为 8 维残差动作：
  - `left_hip_roll`
  - `right_hip_roll`
  - `left_ankle_roll`
  - `right_ankle_roll`
  - `left_hip_pitch`
  - `right_hip_pitch`
  - `left_ankle_pitch`
  - `right_ankle_pitch`
- 残差幅值必须小且保守，默认每个关节残差范围为 `[-0.05, 0.05]` rad。

## 一致性要求

- 环境必须支持零残差一致性测试。
- 当 `delta_q_rl = 0` 时，系统行为应尽量等价于 pure MPC baseline。
- 因此 residual 相关实现必须是可加的、有界的、可关闭的。

## 工程约束

- 优先复用 `pure_mpc_baseline/` 中已有模块，不要复制其逻辑。
- 接口设计要清晰，便于后续扩展 PPO 训练、评估和消融实验。
- 优先选择简单、可审计、数据流明确的实现方式，避免隐藏耦合。
