"""地形与扰动验证统一场景验证配置层。

本目录只负责：
1. 统一多地形验证与外力扰动验证的实验配置；
2. 提供标准场景配置工厂函数；
3. 为后续地形与扰动验证包装脚本提供统一入口。

本目录不重写控制器，不修改 pure_mpc_baseline 与 mpc_guided_drl。
"""

from terrain_disturbance_validation.terrain_config import TerrainExperimentConfig
from terrain_disturbance_validation.terrain_types import (
    create_flat_config,
    create_rough_config,
    create_slope_config,
    create_stairs_config,
)

__all__ = [
    "TerrainExperimentConfig",
    "create_flat_config",
    "create_slope_config",
    "create_stairs_config",
    "create_rough_config",
]
