# Mainline Manifest

本文件列出当前 GitHub 工作副本保留的主线模块和用途。实验输出、旧 checkpoint、批量截图和归档材料已从默认仓库内容中移除。

## 第一阶段：机器人建模

目录：[model_and_tests](../model_and_tests)

- [humanoid_12dof_fullbody.urdf](../model_and_tests/humanoid_12dof_fullbody.urdf)  
  12 自由度下肢人形机器人 URDF，是后续 MPC 和 DRL 实验的模型底座。

- [test_humanoid_joint_check.py](../model_and_tests/test_humanoid_joint_check.py)  
  基础关节方向、关节映射和控制检查脚本。

- [test_humanoid_stand.py](../model_and_tests/test_humanoid_stand.py)  
  平地站立建模验证脚本，用于确认 URDF、关节限位和基础控制正常。

- [capture_model_screenshots.py](../model_and_tests/capture_model_screenshots.py)  
  模型截图工具，用于文档或论文插图。

- [collect_model_validation_results.py](../model_and_tests/collect_model_validation_results.py)  
  收集建模验证指标的辅助脚本。

## 第二阶段：Pure MPC Baseline

目录：[pure_mpc_baseline](../pure_mpc_baseline)

- [config.py](../pure_mpc_baseline/config.py)  
  Pure MPC baseline 的统一配置入口。

- [gait_scheduler.py](../pure_mpc_baseline/gait_scheduler.py)  
  生成相位、支撑腿、脚步和 ZMP 参考序列。

- [foot_trajectory.py](../pure_mpc_baseline/foot_trajectory.py)  
  将脚步目标转换为连续摆动脚轨迹。

- [preview_controller.py](../pure_mpc_baseline/preview_controller.py)  
  生成 preview-style CoM/ZMP 参考。

- [robot_kinematics.py](../pure_mpc_baseline/robot_kinematics.py)  
  根据 pelvis 和双脚目标生成 12 自由度关节目标。

- [stabilizer.py](../pure_mpc_baseline/stabilizer.py)  
  根据 base roll/pitch 做低层姿态补偿。

- [pybullet_runner.py](../pure_mpc_baseline/pybullet_runner.py)  
  PyBullet 连接、加载、关节控制和跌倒检测封装。

- [test_mpc_walk.py](../pure_mpc_baseline/test_mpc_walk.py)  
  Pure MPC walking pipeline 主入口。

## 第三阶段：MPC 引导的 Residual PPO

目录：[mpc_guided_drl](../mpc_guided_drl)

- [AGENTS.md](../mpc_guided_drl/AGENTS.md)  
  residual RL 设计约束说明。

- [residual_config.py](../mpc_guided_drl/residual_config.py)  
  residual RL 的动作、观测、奖励、训练和环境配置。

- [action_wrapper.py](../mpc_guided_drl/action_wrapper.py)  
  将 PPO 动作映射成 8 维小残差，并叠加到 Pure MPC 关节目标上。

- [observation_builder.py](../mpc_guided_drl/observation_builder.py)  
  构建 residual PPO observation。

- [reward_design.py](../mpc_guided_drl/reward_design.py)  
  定义 residual PPO reward。

- [residual_env.py](../mpc_guided_drl/residual_env.py)  
  复用 Pure MPC teacher 主链，并在 stabilizer 后叠加 residual action。

- [train_residual_ppo.py](../mpc_guided_drl/train_residual_ppo.py)  
  平地主线 residual PPO 训练脚本。

- [evaluate_residual_ppo.py](../mpc_guided_drl/evaluate_residual_ppo.py)  
  零残差一致性测试与随机残差测试。

- [run_trained_policy.py](../mpc_guided_drl/run_trained_policy.py)  
  加载 checkpoint 做策略回放。

- [inspect_checkpoint.py](../mpc_guided_drl/inspect_checkpoint.py)  
  不启动 PyBullet，直接查看 checkpoint 元信息。

## 地形与扰动验证：MPC Expert + BC + PPO

目录：[mpc_guided_bc_ppo](../mpc_guided_bc_ppo)

该目录保留从 MPC expert 数据采集、BC 行为克隆到 PPO warm-start 的实验链路。默认不包含 `.npz` 数据集和 `.pt` 权重，需要按 README 重新生成。

关键入口：

- [collect_mpc_expert_dataset.py](../mpc_guided_bc_ppo/collect_mpc_expert_dataset.py)
- [train_bc_policy.py](../mpc_guided_bc_ppo/train_bc_policy.py)
- [train_bc_ppo_finetune.py](../mpc_guided_bc_ppo/train_bc_ppo_finetune.py)
- [compare_warmstart_vs_residual.py](../mpc_guided_bc_ppo/compare_warmstart_vs_residual.py)

## 第五阶段：地形和扰动验证

目录：[terrain_disturbance_validation](../terrain_disturbance_validation)

- [terrain_types.py](../terrain_disturbance_validation/terrain_types.py)  
  地形类型定义。

- [terrain_config.py](../terrain_disturbance_validation/terrain_config.py)  
  地形验证配置。

- [terrain_builder.py](../terrain_disturbance_validation/terrain_builder.py)  
  PyBullet 地形构建工具。

- [evaluate_terrain_case.py](../terrain_disturbance_validation/evaluate_terrain_case.py)  
  单个地形/扰动 case 的评估入口。

- [run_terrain_benchmark.py](../terrain_disturbance_validation/run_terrain_benchmark.py)  
  多地形 benchmark 入口。

## 展示资产

目录：[docs/figures](figures)

仅保留 4 张代表性截图用于 README 展示。批量截图、实验轨迹 CSV 和模型权重不进入 Git 仓库。
