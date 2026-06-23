# Contributing

本项目目前以个人研究和论文实验复现为主。提交修改时请遵守以下约定：

1. 不提交训练权重、完整日志、批量截图、TensorBoard 文件或临时 CSV。
2. 新增实验脚本时，在 README 或 `docs/` 中说明输入、输出和推荐运行命令。
3. 修改控制逻辑时，至少运行：

```powershell
python -m compileall .
```

4. 如果改动影响 PyBullet 运行链路，补充一条无 GUI 的 smoke test 命令。
5. 保持路径为相对路径，不写入本机绝对路径。
