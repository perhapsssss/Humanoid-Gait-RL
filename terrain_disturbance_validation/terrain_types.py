"""地形与扰动验证标准场景配置工厂函数。"""

from __future__ import annotations

from terrain_disturbance_validation.terrain_config import TerrainExperimentConfig


def create_flat_config() -> TerrainExperimentConfig:
    """创建平地配置。"""

    return TerrainExperimentConfig(
        terrain_type="flat",
        slope_deg=0.0,
        stair_height=0.0,
        stair_count=0,
        rough_height=0.0,
    )


def create_slope_config(slope_deg: float) -> TerrainExperimentConfig:
    """创建坡地配置。"""

    return TerrainExperimentConfig(
        terrain_type="slope",
        slope_deg=float(slope_deg),
        stair_height=0.0,
        stair_count=0,
        rough_height=0.0,
    )


def create_stairs_config(stair_height: float, stair_count: int) -> TerrainExperimentConfig:
    """创建楼梯配置。"""

    return TerrainExperimentConfig(
        terrain_type="stairs",
        slope_deg=0.0,
        stair_height=float(stair_height),
        stair_count=int(stair_count),
        rough_height=0.0,
    )


def create_rough_config(rough_height: float) -> TerrainExperimentConfig:
    """创建粗糙地形配置。"""

    return TerrainExperimentConfig(
        terrain_type="rough",
        slope_deg=0.0,
        stair_height=0.0,
        stair_count=0,
        rough_height=float(rough_height),
    )


__all__ = [
    "create_flat_config",
    "create_slope_config",
    "create_stairs_config",
    "create_rough_config",
]
