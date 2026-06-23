"""地形与扰动验证统一实验配置。

本文件只负责定义“场景层”的统一配置，不包含控制器逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass


SUPPORTED_TERRAIN_TYPES = ("flat", "slope", "stairs", "rough")


@dataclass
class TerrainExperimentConfig:
    """统一的地形与扰动验证实验配置。

    该配置用于同时描述：
    - 地形类型与地形参数
    - 接触摩擦参数
    - 是否注入外力扰动及其参数
    - 单次实验的最大步数
    """

    terrain_type: str = "flat"
    slope_deg: float = 0.0
    stair_height: float = 0.0
    stair_count: int = 0
    rough_height: float = 0.0
    rough_rows: int = 64
    rough_cols: int = 64
    friction: float = 1.0
    inject_push_disturbance: bool = False
    push_force_x: float = 0.0
    push_force_y: float = 0.0
    push_start_step: int = 120
    push_duration_steps: int = 1
    max_steps: int = 200

    def __post_init__(self) -> None:
        """对关键字段做轻量校验，避免无效实验配置。"""

        self.terrain_type = str(self.terrain_type).strip().lower()
        if self.terrain_type not in SUPPORTED_TERRAIN_TYPES:
            raise ValueError(
                f"不支持的 terrain_type: {self.terrain_type}，"
                f"可选值为 {SUPPORTED_TERRAIN_TYPES}。"
            )

        self.slope_deg = float(self.slope_deg)
        self.stair_height = float(self.stair_height)
        self.stair_count = int(self.stair_count)
        self.rough_height = float(self.rough_height)
        self.rough_rows = int(self.rough_rows)
        self.rough_cols = int(self.rough_cols)
        self.friction = float(self.friction)
        self.inject_push_disturbance = bool(self.inject_push_disturbance)
        self.push_force_x = float(self.push_force_x)
        self.push_force_y = float(self.push_force_y)
        self.push_start_step = int(self.push_start_step)
        self.push_duration_steps = int(self.push_duration_steps)
        self.max_steps = int(self.max_steps)

        if self.stair_count < 0:
            raise ValueError("stair_count 不能为负数。")
        if self.rough_rows <= 0 or self.rough_cols <= 0:
            raise ValueError("rough_rows 和 rough_cols 必须为正整数。")
        if self.friction <= 0.0:
            raise ValueError("friction 必须为正数。")
        if self.push_start_step < 0:
            raise ValueError("push_start_step 不能为负数。")
        if self.push_duration_steps <= 0:
            raise ValueError("push_duration_steps 必须为正整数。")
        if self.max_steps <= 0:
            raise ValueError("max_steps 必须为正整数。")


__all__ = [
    "SUPPORTED_TERRAIN_TYPES",
    "TerrainExperimentConfig",
]
