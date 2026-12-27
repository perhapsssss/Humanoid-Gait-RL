# Artifacts and Data Policy

本仓库默认只跟踪源码、文档、URDF 和少量展示图。以下内容应放在本地工作区、Release、网盘、Zenodo 或 Git LFS，而不是普通 Git 历史中：

- `*.pt`, `*.pth`, `*.ckpt`: PyTorch checkpoint
- `*.zip`: stable-baselines 或压缩模型
- `*.npz`, `*.npy`: 专家数据集和中间数组
- `*.csv`: 训练日志、轨迹、实验汇总
- `runs/`, `logs/`, `outputs/`, `results/`, `eval/`
- TensorBoard event 文件

## 推荐目录

```text
local_artifacts/
├── checkpoints/
├── datasets/
├── results/
└── tensorboard/
```

`local_artifacts/` 不应提交到 Git。需要在代码中使用这些文件时，建议通过命令行参数传入路径。

## 发布建议

- 小型、精选、可读的结果表可以整理成 Markdown 放入 `docs/`。
- 大型模型和完整实验结果建议创建 GitHub Release，并在 Release notes 中记录训练命令、commit SHA 和环境。
- 论文最终复现实验建议同步到 Zenodo 生成 DOI。

例外：docs/sample/ 保留固定实验的小型轨迹、摘要、图、仿真 GIF 和短训练输出，供审阅和复核。
