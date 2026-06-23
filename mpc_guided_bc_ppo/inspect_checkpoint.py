"""Residual PPO checkpoint 信息查看工具。

用途：
1. 不启动 PyBullet；
2. 只读取 checkpoint 文件；
3. 快速查看训练元信息和评估摘要。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import torch


def load_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    """加载 checkpoint 文件。"""

    resolved_path = Path(checkpoint_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"未找到 checkpoint 文件：{resolved_path}")

    checkpoint = torch.load(resolved_path, map_location="cpu")
    checkpoint["resolved_path"] = str(resolved_path)
    return checkpoint


def print_checkpoint_info(checkpoint: Dict[str, Any]) -> None:
    """打印 checkpoint 元信息。"""

    training_config = checkpoint.get("training_config", {})
    evaluation_summary = checkpoint.get("evaluation_summary")

    print("Checkpoint Info:")
    print(f"  checkpoint path: {checkpoint.get('resolved_path', 'unknown')}")
    print(f"  save_type: {checkpoint.get('save_type', 'unknown')}")
    print(f"  global_step: {training_config.get('global_step', 'unknown')}")
    print(f"  update_index: {training_config.get('update_index', 'unknown')}")
    print(f"  obs_dim: {training_config.get('obs_dim', 'unknown')}")
    print(f"  action_dim: {training_config.get('action_dim', 'unknown')}")
    print(f"  algorithm: {training_config.get('algorithm', 'unknown')}")
    print(f"  mean_episode_reward: {training_config.get('mean_episode_reward', 'unknown')}")
    print(f"  mean_survival_steps: {training_config.get('mean_survival_steps', 'unknown')}")
    print(f"  mean_forward_distance: {training_config.get('mean_forward_distance', 'unknown')}")

    if evaluation_summary is not None:
        print("  evaluation_summary:")
        _print_nested_dict(evaluation_summary, indent=4)


def _print_nested_dict(data: Any, indent: int) -> None:
    """递归打印嵌套字典。"""

    prefix = " " * indent
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                print(f"{prefix}{key}:")
                _print_nested_dict(value, indent=indent + 2)
            else:
                print(f"{prefix}{key}: {value}")
    else:
        print(f"{prefix}{data}")


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="查看 residual PPO checkpoint 的元信息。")
    parser.add_argument("--checkpoint", type=str, required=True, help="checkpoint 路径。")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    print_checkpoint_info(checkpoint)

    # 如何运行：
    #   python mpc_guided_bc_ppo/inspect_checkpoint.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run4_last.pt
    #   python mpc_guided_bc_ppo/inspect_checkpoint.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run4_best_deterministic.pt
    #   python mpc_guided_bc_ppo/inspect_checkpoint.py --checkpoint mpc_guided_bc_ppo/checkpoints/residual_ppo_run4_best_stochastic.pt

