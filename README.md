# Humanoid-Gait-RL

人形机器人步态控制实验项目，包含 12 自由度人形机器人建模、Pure MPC baseline、MPC 引导的 residual PPO，以及地形/扰动验证脚本。项目主要面向仿真复现、论文实验整理和后续强化学习步态控制迭代。

> 注意：本仓库只保留源码、配置、文档、URDF 和少量展示图片。训练权重、专家数据、日志、批量截图和完整实验结果不进入 Git，避免仓库体积膨胀。需要这些产物时请按文档重新生成，或单独通过 Release / 网盘 / Git LFS 管理。

## 项目结构

```text
.
├── model_and_tests/             # 12DOF 机器人 URDF 与基础建模验证
├── pure_mpc_baseline/           # Pure MPC walking baseline
├── mpc_guided_drl/              # MPC + residual PPO 平地主线
├── mpc_guided_bc_ppo/           # MPC expert -> BC -> PPO warm-start 对比
├── terrain_disturbance_validation/   # 地形、坡面和扰动验证脚本
├── docs/                        # 项目文档和少量展示图
└── examples/                    # 预留示例入口
```

更详细的主线文件说明见 [docs/mainline_manifest.md](docs/mainline_manifest.md)。

## 方法路线

```text
URDF 建模
  -> Pure MPC walking baseline
  -> MPC teacher + residual PPO
  -> MPC expert data + BC initialization + PPO fine-tuning
  -> 平地、扰动、斜坡和组合地形验证
```

核心控制形式：

```text
q_final = q_mpc + delta_q_rl
```

其中 `q_mpc` 来自 Pure MPC / teacher controller，`delta_q_rl` 是 PPO 学到的关键关节残差。

## 环境安装

建议使用 Python 3.10 或 3.11。

```powershell
cd Humanoid-Gait-RL
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux / macOS：

```bash
cd Humanoid-Gait-RL
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 快速运行

### 1. 机器人建模检查

```powershell
python model_and_tests/test_humanoid_joint_check.py
python model_and_tests/test_humanoid_stand.py
```

### 2. Pure MPC 平地行走

```powershell
python pure_mpc_baseline/test_mpc_walk.py --render --max-steps 200 --target-vx 0.01
```

无 GUI 快速验证：

```powershell
python pure_mpc_baseline/test_mpc_walk.py --no-render --max-steps 200 --target-vx 0.01
```

### 3. Residual PPO 一致性评估

```powershell
python mpc_guided_drl/evaluate_residual_ppo.py --max-steps 200 --random
```

### 4. BC + PPO 流程

```powershell
python mpc_guided_bc_ppo/collect_mpc_expert_dataset.py --episodes 10 --max-steps 400 --out mpc_guided_bc_ppo/datasets/mpc_expert_dataset.npz --no-gui
python mpc_guided_bc_ppo/train_bc_policy.py --data mpc_guided_bc_ppo/datasets/mpc_expert_dataset.npz --out mpc_guided_bc_ppo/checkpoints/bc_policy.pt
python mpc_guided_bc_ppo/train_bc_ppo_finetune.py --bc-checkpoint mpc_guided_bc_ppo/checkpoints/bc_policy.pt
```

生成的数据集和模型会被 `.gitignore` 排除。

## 展示图

| 平地行走 | 平地扰动 | 斜坡行走 | 斜坡扰动 |
| --- | --- | --- | --- |
| ![flat walk](docs/figures/01_flat_no_disturbance_step0000.png) | ![flat disturbance](docs/figures/02_flat_disturbance_step0180.png) | ![slope walk](docs/figures/03_slope_no_disturbance_step0180.png) | ![slope disturbance](docs/figures/04_slope_disturbance_step0180.png) |

## 数据和模型管理

默认不提交以下内容：

- `checkpoints/`, `runs/`, `logs/`, `outputs/`, `results/`, `eval/`
- `*.pt`, `*.pth`, `*.zip`, `*.npz`, `*.npy`, `*.csv`
- `__pycache__/`, `.pytest_cache/`

如果需要公开可复现实验结果，推荐：

1. 小型示例结果放入 `docs/` 或 `results_sample/`。
2. 训练好的权重、完整 CSV、TensorBoard 日志放 GitHub Release 或 Zenodo。
3. 必须放 Git 历史中的大文件再使用 Git LFS。

更多说明见 [docs/artifacts.md](docs/artifacts.md)。

## 验证

基本语法检查：

```powershell
python -m compileall .
```

GitHub Actions 中默认执行同样的编译检查，避免提交语法错误。

## 已知限制

- 当前代码仍保留部分脚本式入口，尚未完全封装成标准 Python package。
- PyBullet 仿真不等同真实机器人表现，不能直接作为硬件控制器使用。
- 仓库不包含默认 checkpoint，因此涉及策略回放的命令需要先训练或手动放置模型文件。
- 部分实验参数是论文验证阶段的小预算设置，不代表最终控制性能上限。

## 许可

当前仓库采用保留版权的默认许可。若准备公开开源，请先决定使用 MIT、Apache-2.0、BSD-3-Clause 或其他许可证，并替换 [LICENSE](LICENSE)。
