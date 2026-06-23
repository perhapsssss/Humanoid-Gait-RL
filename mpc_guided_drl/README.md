# mpc_guided_drl 使用说明

## 1. 目录定位

`mpc_guided_drl` 是毕业设计第三阶段目录，用于在 `pure_mpc_baseline` 之上加入 residual RL。

本阶段的控制形式固定为：

```text
q_final = q_mpc_stabilized + delta_q_rl
```

其中：

- `q_mpc_stabilized` 来自 pure MPC 主链
- `delta_q_rl` 来自 residual PPO
- RL 只做小残差修正、跟踪补偿和扰动恢复
- RL 不替代 gait scheduler、preview controller、robot kinematics

---

## 2. 文件作用

### 2.1 配置与约束

#### `mpc_guided_drl/AGENTS.md`

作用：

- 约束第三阶段代码设计边界
- 明确 `pure_mpc_baseline` 冻结，`mpc_guided_drl` 只做 residual RL

#### `mpc_guided_drl/residual_config.py`

作用：

- 管理 residual RL 的统一参数
- 包括动作、观测、奖励、训练、环境和扰动配置

当前环境配置中还包括参数化扰动开关：

- `inject_push_disturbance`
- `push_force_x`
- `push_force_y`
- `push_force_z`
- `push_start_step`
- `push_duration_steps`
- `push_repeat_interval`
- `push_body_frame`

---

### 2.2 residual RL 核心模块

#### `mpc_guided_drl/action_wrapper.py`

作用：

- 把 PPO 的归一化动作解码成 8 维关节残差
- 对 residual 动作做平滑
- 将 residual 动作叠加到 teacher 关节目标上

#### `mpc_guided_drl/observation_builder.py`

作用：

- 构建 residual PPO 的 observation
- 同时包含机器人状态、MPC 当前参考和跟踪误差

#### `mpc_guided_drl/reward_design.py`

作用：

- 构建 residual PPO 的奖励函数
- 奖励目标是更稳、更贴近参考、更抗扰，而不是从零学走路

#### `mpc_guided_drl/residual_env.py`

作用：

- residual RL 环境
- 复用 pure MPC 主链：

```text
gait_scheduler
-> foot_trajectory
-> preview_controller
-> robot_kinematics
-> stabilizer
-> residual action
```

---

### 2.3 训练、评估、回放入口

#### `mpc_guided_drl/evaluate_residual_ppo.py`

作用：

- 做环境正确性验证
- 包括零残差一致性测试和随机残差测试

#### `mpc_guided_drl/train_residual_ppo.py`

作用：

- 训练 residual PPO
- 支持从零训练、断点续训、定期评估、best checkpoint 自动保存

会自动维护三类 checkpoint：

- `*_last.pt`
- `*_best_deterministic.pt`
- `*_best_stochastic.pt`

#### `mpc_guided_drl/run_trained_policy.py`

作用：

- 加载 checkpoint
- 在 `ResidualMPCEnv` 中回放一个 episode
- 支持 deterministic / stochastic 回放
- 现在也支持带扰动参数回放

#### `mpc_guided_drl/inspect_checkpoint.py`

作用：

- 不启动 PyBullet
- 直接查看 checkpoint 元信息和保存时的 `evaluation_summary`

#### `mpc_guided_drl/evaluate_disturbance_recovery.py`

作用：

- 做单次外力扰动恢复评估
- 支持：
  - `pure_mpc`
  - `residual + deterministic`
  - `residual + stochastic`

#### `mpc_guided_drl/run_disturbance_benchmark.py`

作用：

- 批量运行扰动恢复 benchmark
- 比较：
  - `pure_mpc`
  - `residual_deterministic`
  - `residual_stochastic`
- 支持输出 CSV

---

## 3. checkpoint 命名规则

给定基础保存路径：

```powershell
python mpc_guided_drl/train_residual_ppo.py --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt
```

训练脚本会自动维护：

- `mpc_guided_drl/checkpoints/residual_ppo_run2_last.pt`
- `mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt`
- `mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt`

含义：

- `last`：每次 update 后覆盖保存
- `best_deterministic`：deterministic 评估更优时更新
- `best_stochastic`：stochastic 评估更优时更新

---

## 4. 命令语法

### 4.1 环境正确性验证

语法：

```powershell
python mpc_guided_drl/evaluate_residual_ppo.py [--render] [--max-steps N] [--random]
```

常用命令：

```powershell
python mpc_guided_drl/evaluate_residual_ppo.py
python mpc_guided_drl/evaluate_residual_ppo.py --max-steps 200
python mpc_guided_drl/evaluate_residual_ppo.py --max-steps 200 --random
python mpc_guided_drl/evaluate_residual_ppo.py --render --max-steps 200 --random
```

---

### 4.2 从零开始训练 residual PPO

语法：

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps N --save-path PATH [--render]
```

常用命令：

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 5000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 20000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 5000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt --render
```

说明：

- 默认每 `10` 个 update 自动做 deterministic / stochastic 双评估
- 训练中会自动维护 `last / best_deterministic / best_stochastic`

---

### 4.3 从已有 checkpoint 继续训练

语法：

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps N --save-path PATH --resume-from CHECKPOINT [--render]
```

常用命令：

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 40000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt --resume-from mpc_guided_drl/checkpoints/residual_ppo_run2_last.pt
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 40000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt --resume-from mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 40000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt --resume-from mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt
```

---

### 4.4 回放训练好的策略

语法：

```powershell
python mpc_guided_drl/run_trained_policy.py --checkpoint CHECKPOINT [--render] [--max-steps N] [--stochastic] [--push-force-x FX] [--push-force-y FY] [--push-start-step S] [--push-duration-steps D]
```

说明：

- 默认是 deterministic 回放
- 加 `--stochastic` 后改为随机采样回放
- 只要提供任一 `push` 参数，就会自动开启扰动

常用命令：

```powershell
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --render
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt --render
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --max-steps 200
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt --render --stochastic
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --render --push-force-x 35 --push-start-step 120 --push-duration-steps 1
```

输出包括：

- checkpoint metadata
- 保存时的 `evaluation_summary`
- 实际回放 summary
- 当前扰动参数

---

### 4.5 单次扰动恢复评估

语法：

```powershell
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode MODE [--checkpoint CHECKPOINT] [--deterministic true|false] [--max-steps N] [--push-force-x FX] [--push-force-y FY] [--push-start-step S] [--push-duration-steps D] [--render]
```

常用命令：

```powershell
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode pure_mpc --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --deterministic true --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt --deterministic false --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
```

输出 summary 至少包括：

- `survival_steps`
- `forward_distance`
- `final_height`
- `final_pitch_deg`
- `final_roll_deg`
- `max_abs_pitch_deg`
- `max_abs_roll_deg`
- `terminated_reason`
- `disturbance_applied_step`
- `recovery_success`
- `recovery_steps`

---

### 4.6 批量扰动恢复 benchmark

语法：

```powershell
python mpc_guided_drl/run_disturbance_benchmark.py --checkpoint CHECKPOINT [--num-trials N] [--max-steps N] [--push-force-x FX] [--push-start-step S] [--push-duration-steps D] [--output-csv PATH] [--include-stochastic]
```

常用命令：

```powershell
python mpc_guided_drl/run_disturbance_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
python mpc_guided_drl/run_disturbance_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 10 --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv mpc_guided_drl/checkpoints/run2_disturbance_benchmark.csv
```

每次 trial 会记录：

- `trial_id`
- `mode`
- `survival_steps`
- `forward_distance`
- `final_height`
- `max_abs_pitch_deg`
- `max_abs_roll_deg`
- `terminated_reason`
- `recovery_success`
- `recovery_steps`

最终会输出每组：

- `recovery_success_rate`
- `mean_survival_steps`
- `mean_forward_distance`
- `mean_recovery_steps`

---

### 4.7 查看 checkpoint 元信息

语法：

```powershell
python mpc_guided_drl/inspect_checkpoint.py --checkpoint CHECKPOINT
```

常用命令：

```powershell
python mpc_guided_drl/inspect_checkpoint.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_last.pt
python mpc_guided_drl/inspect_checkpoint.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt
python mpc_guided_drl/inspect_checkpoint.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_stochastic.pt
```

---

## 5. 典型工作流

### 5.1 先做环境正确性检查

```powershell
python mpc_guided_drl/evaluate_residual_ppo.py --max-steps 200 --random
```

### 5.2 启动第一轮训练

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 20000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt
```

### 5.3 查看当前最优模型

```powershell
python mpc_guided_drl/inspect_checkpoint.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --render
```

### 5.4 做单次扰动恢复对比

```powershell
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode pure_mpc --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
python mpc_guided_drl/evaluate_disturbance_recovery.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --deterministic true --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1
```

### 5.5 做批量扰动 benchmark

```powershell
python mpc_guided_drl/run_disturbance_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 10 --max-steps 240 --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv mpc_guided_drl/checkpoints/run2_disturbance_benchmark.csv
```

### 5.6 分段短训并继续优化

```powershell
python mpc_guided_drl/train_residual_ppo.py --total-timesteps 40000 --save-path mpc_guided_drl/checkpoints/residual_ppo_run2.pt --resume-from mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt
```

---

## 6. 如何判断模型是否合理

先看 checkpoint metadata：

```powershell
python mpc_guided_drl/inspect_checkpoint.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt
```

再看实际回放：

```powershell
python mpc_guided_drl/run_trained_policy.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --max-steps 200
```

如果 `evaluation_summary` 和真实回放 summary 在字段意义和量纲上基本一致，说明保存和回放流程正常。

---

## 7. 简要建议

- 日常训练优先不要开 `--render`
- 先看 `survival_steps` 和姿态峰值，再看前进距离
- 只想快速查模型信息时，优先用 `inspect_checkpoint.py`
- 做恢复实验时，优先固定一套标准扰动参数，再比较不同模式

---

## 8. 一句话工作流

1. 用 `evaluate_residual_ppo.py` 检查 residual 环境是否接对  
2. 用 `train_residual_ppo.py` 训练并自动维护 `last / best_deterministic / best_stochastic`  
3. 用 `inspect_checkpoint.py` 快速查看 metadata  
4. 用 `run_trained_policy.py` 回放 checkpoint  
5. 用 `evaluate_disturbance_recovery.py` 做单次扰动恢复评估  
6. 用 `run_disturbance_benchmark.py` 做批量抗扰 benchmark  
