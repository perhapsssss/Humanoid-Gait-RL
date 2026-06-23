"""BC 专家数据集封装。

提供：
1. 从 `.npz` 加载 `(observations, expert_actions)`；
2. 训练 / 验证划分；
3. `torch.utils.data.Dataset` 风格访问；
4. 数据集摘要打印。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class MPCExpertDataset(Dataset):
    """基于 `.npz` 专家数据的 PyTorch Dataset。"""

    def __init__(
        self,
        dataset_path: str | Path,
        split: str = "all",
        val_ratio: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.dataset_path = Path(dataset_path).resolve()
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"数据集文件不存在: {self.dataset_path}")

        with np.load(self.dataset_path, allow_pickle=True) as data:
            if "observations" not in data or "expert_actions" not in data:
                raise KeyError("npz 文件必须至少包含 `observations` 与 `expert_actions`。")

            self.observations = np.asarray(data["observations"], dtype=np.float32)
            self.expert_actions = np.asarray(data["expert_actions"], dtype=np.float32)
            metadata_array = data["metadata"] if "metadata" in data else None

        if self.observations.ndim != 2:
            raise ValueError("`observations` 应为二维数组 `[N, obs_dim]`。")
        if self.expert_actions.ndim != 2:
            raise ValueError("`expert_actions` 应为二维数组 `[N, action_dim]`。")
        if self.observations.shape[0] != self.expert_actions.shape[0]:
            raise ValueError("`observations` 与 `expert_actions` 的样本数必须一致。")

        self.metadata = _parse_metadata(metadata_array)
        self.split = split
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)

        self.indices = _build_split_indices(
            num_samples=self.observations.shape[0],
            split=split,
            val_ratio=self.val_ratio,
            seed=self.seed,
        )

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample_index = int(self.indices[index])
        observation = torch.from_numpy(self.observations[sample_index])
        expert_action = torch.from_numpy(self.expert_actions[sample_index])
        return {
            "observation": observation,
            "expert_action": expert_action,
        }

    @property
    def obs_dim(self) -> int:
        return int(self.observations.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.expert_actions.shape[1])

    @property
    def num_total_samples(self) -> int:
        return int(self.observations.shape[0])

    def summary_dict(self) -> Dict[str, object]:
        joint_names = self.metadata.get("joint_names", ())
        return {
            "dataset_path": str(self.dataset_path),
            "split": self.split,
            "split_num_samples": int(len(self)),
            "num_total_samples": self.num_total_samples,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "val_ratio": float(self.val_ratio),
            "joint_names": tuple(joint_names) if isinstance(joint_names, Sequence) else joint_names,
            "metadata": self.metadata,
        }

    def print_summary(self) -> None:
        summary = self.summary_dict()
        print("[dataset] summary")
        for key, value in summary.items():
            print(f"  - {key}: {value}")

    def train_val_split(
        self,
        val_ratio: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> tuple["MPCExpertDataset", "MPCExpertDataset"]:
        """返回同一路径上的 train / val 两个视图。"""

        effective_val_ratio = self.val_ratio if val_ratio is None else float(val_ratio)
        effective_seed = self.seed if seed is None else int(seed)
        train_dataset = MPCExpertDataset(
            dataset_path=self.dataset_path,
            split="train",
            val_ratio=effective_val_ratio,
            seed=effective_seed,
        )
        val_dataset = MPCExpertDataset(
            dataset_path=self.dataset_path,
            split="val",
            val_ratio=effective_val_ratio,
            seed=effective_seed,
        )
        return train_dataset, val_dataset


def load_expert_dataset(
    dataset_path: str | Path,
    split: str = "all",
    val_ratio: float = 0.1,
    seed: int = 0,
) -> MPCExpertDataset:
    """便捷加载函数。"""

    return MPCExpertDataset(
        dataset_path=dataset_path,
        split=split,
        val_ratio=val_ratio,
        seed=seed,
    )


def _parse_metadata(metadata_array: Optional[np.ndarray]) -> Dict[str, object]:
    if metadata_array is None:
        return {}
    if isinstance(metadata_array, np.ndarray) and metadata_array.shape == ():
        return dict(metadata_array.item())
    if isinstance(metadata_array, np.ndarray) and metadata_array.size == 1:
        return dict(metadata_array.reshape(()).item())
    return {}


def _build_split_indices(
    num_samples: int,
    split: str,
    val_ratio: float,
    seed: int,
) -> np.ndarray:
    if split not in {"all", "train", "val"}:
        raise ValueError("split 只能是 `all`、`train` 或 `val`。")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio 必须满足 `0 <= val_ratio < 1`。")

    all_indices = np.arange(num_samples, dtype=np.int64)
    if split == "all" or num_samples == 0 or val_ratio == 0.0:
        return all_indices if split != "val" else np.asarray([], dtype=np.int64)

    rng = np.random.default_rng(seed)
    shuffled_indices = np.array(all_indices, copy=True)
    rng.shuffle(shuffled_indices)

    val_count = int(round(num_samples * val_ratio))
    val_count = min(max(val_count, 1), num_samples - 1) if num_samples > 1 else num_samples

    val_indices = np.sort(shuffled_indices[:val_count])
    train_indices = np.sort(shuffled_indices[val_count:])

    if split == "train":
        return train_indices
    return val_indices


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="加载并打印 BC 专家数据集摘要。")
    parser.add_argument("dataset_path", type=str, help="数据集 npz 路径。")
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "val"])
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例。")
    parser.add_argument("--seed", type=int, default=0, help="划分随机种子。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset = load_expert_dataset(
        dataset_path=args.dataset_path,
        split=args.split,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    dataset.print_summary()


if __name__ == "__main__":
    main()


__all__ = [
    "MPCExpertDataset",
    "load_expert_dataset",
]
