"""行为克隆 BC 训练脚本。

目标：
1. 读取 `(observation, expert_action)` 专家数据；
2. 训练一个直接预测 expert joint targets 的策略；
3. 保存可供 `run_bc_policy.py` 回放、以及 `train_bc_ppo_finetune.py`
   复用 backbone 权重的 BC checkpoint。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.expert_dataset import MPCExpertDataset
except ImportError:
    from expert_dataset import MPCExpertDataset


class BCPolicy(nn.Module):
    """最小 BC 策略网络。

    - `backbone` 与 PPO actor backbone 结构保持一致，便于后续 warm start。
    - `action_head` 直接输出 8 维 expert joint targets，而不是 residual。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)

        layers: list[nn.Module] = []
        last_dim = self.obs_dim
        for hidden_dim in self.hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.Tanh())
            last_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.action_head = nn.Linear(last_dim, self.action_dim)

        self._init_parameters()

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.backbone(observations)
        return self.action_head(features)

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.action_head.weight, gain=1.0)


def train_bc_policy(
    dataset_path: str | Path,
    save_path: str | Path = "mpc_guided_bc_ppo/checkpoints/bc_policy.pt",
    epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 1.0e-3,
    val_ratio: float = 0.1,
    seed: int = 0,
) -> Path:
    """训练 BC policy 并保存 checkpoint。"""

    if epochs <= 0:
        raise ValueError("epochs 必须为正整数。")
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数。")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate 必须为正数。")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    train_dataset = MPCExpertDataset(
        dataset_path=dataset_path,
        split="train",
        val_ratio=val_ratio,
        seed=seed,
    )
    val_dataset = MPCExpertDataset(
        dataset_path=dataset_path,
        split="val",
        val_ratio=val_ratio,
        seed=seed,
    )

    if len(train_dataset) == 0:
        raise RuntimeError("训练集为空，无法训练 BC policy。")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    policy = BCPolicy(
        obs_dim=train_dataset.obs_dim,
        action_dim=train_dataset.action_dim,
        hidden_sizes=(128, 128),
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    final_train_loss = float("nan")
    final_val_loss = float("nan")

    print(
        f"start BC training | dataset={Path(dataset_path).resolve()} | "
        f"train_samples={len(train_dataset)} | val_samples={len(val_dataset)} | "
        f"obs_dim={train_dataset.obs_dim} | action_dim={train_dataset.action_dim}"
    )

    for epoch in range(1, epochs + 1):
        policy.train()
        train_losses: list[float] = []
        for batch in train_loader:
            observations = batch["observation"].to(device=device, dtype=torch.float32)
            expert_actions = batch["expert_action"].to(device=device, dtype=torch.float32)

            predictions = policy(observations)
            loss = F.mse_loss(predictions, expert_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        policy.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                observations = batch["observation"].to(device=device, dtype=torch.float32)
                expert_actions = batch["expert_action"].to(device=device, dtype=torch.float32)
                predictions = policy(observations)
                loss = F.mse_loss(predictions, expert_actions)
                val_losses.append(float(loss.item()))

        final_train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        final_val_loss = float(np.mean(val_losses)) if val_losses else final_train_loss

        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in policy.state_dict().items()
            }

        print(
            f"epoch={epoch:03d}/{epochs:03d} | "
            f"train_mse={final_train_loss:.6f} | "
            f"val_mse={final_val_loss:.6f} | "
            f"best_val_mse={best_val_loss:.6f}"
        )

    resolved_save_path = _resolve_save_path(save_path)
    resolved_save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": best_state_dict if best_state_dict is not None else policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_config": {
            "obs_dim": int(train_dataset.obs_dim),
            "action_dim": int(train_dataset.action_dim),
            "hidden_sizes": tuple(int(size) for size in policy.hidden_sizes),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "val_ratio": float(val_ratio),
            "seed": int(seed),
            "dataset_path": str(Path(dataset_path).resolve()),
            "dataset_metadata": dict(train_dataset.metadata),
            "joint_names": tuple(train_dataset.metadata.get("joint_names", ())),
            "algorithm": "mpc_guided_bc_policy",
            "target_definition": "expert joint targets for 8 controlled joints",
        },
        "metrics": {
            "best_val_mse": float(best_val_loss),
            "final_train_mse": float(final_train_loss),
            "final_val_mse": float(final_val_loss),
        },
    }
    torch.save(checkpoint, resolved_save_path)
    print(f"BC checkpoint saved: {resolved_save_path}")
    return resolved_save_path


def _resolve_save_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练行为克隆 BC policy。")
    parser.add_argument("--dataset-path", type=str, required=True, help="专家数据集 npz 路径。")
    parser.add_argument(
        "--save-path",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/bc_policy.pt",
        help="BC checkpoint 保存路径。",
    )
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数。")
    parser.add_argument("--batch-size", type=int, default=256, help="batch size。")
    parser.add_argument("--learning-rate", type=float, default=1.0e-3, help="学习率。")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例。")
    parser.add_argument("--seed", type=int, default=0, help="随机种子。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_bc_policy(
        dataset_path=args.dataset_path,
        save_path=args.save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "BCPolicy",
    "train_bc_policy",
]
