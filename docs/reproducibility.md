# Reproducibility Notes

## Environment

推荐 Python 3.10 或 3.11，并使用独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Minimal Checks

```powershell
python -m compileall .
python model_and_tests/test_humanoid_joint_check.py
python pure_mpc_baseline/test_mpc_walk.py --no-render --max-steps 200 --target-vx 0.01
```

## Generated Files

训练和评估会生成 checkpoint、CSV、图片和日志。这些文件默认由 `.gitignore` 排除。复现实验时建议记录：

- 当前 commit SHA
- Python 版本
- 依赖版本
- 运行命令
- 随机种子
- 输出目录

## Checkpoints

本仓库不自带 checkpoint。需要策略回放时，先运行训练脚本生成模型，或从外部 artifact 下载后放到对应的本地目录。
