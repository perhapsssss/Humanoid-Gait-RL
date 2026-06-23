"""地形与扰动验证地形构建工具。

本文件只负责在 PyBullet 中构建实验地形，不包含控制器逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians
from typing import List, Optional

import numpy as np
import pybullet as p
import pybullet_data

from terrain_disturbance_validation.terrain_config import TerrainExperimentConfig


@dataclass
class TerrainBuildResult:
    """一次地形构建的返回句柄。"""

    primary_body_id: int
    body_ids: List[int]


def build_terrain(
    client_id: int,
    terrain_config: TerrainExperimentConfig,
    remove_body_id: Optional[int] = None,
) -> TerrainBuildResult:
    """按统一配置构建地形。"""

    if remove_body_id is not None and remove_body_id >= 0:
        try:
            p.removeBody(remove_body_id, physicsClientId=client_id)
        except Exception:
            pass

    terrain_type = terrain_config.terrain_type
    if terrain_type == "flat":
        return _build_flat_terrain(client_id, terrain_config)
    if terrain_type == "slope":
        return _build_slope_terrain(client_id, terrain_config)
    if terrain_type == "stairs":
        return _build_stairs_terrain(client_id, terrain_config)
    if terrain_type == "rough":
        return _build_rough_terrain(client_id, terrain_config)

    raise ValueError(f"不支持的 terrain_type: {terrain_type}")


def _build_flat_terrain(client_id: int, terrain_config: TerrainExperimentConfig) -> TerrainBuildResult:
    """构建平地。"""

    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
    plane_id = p.loadURDF("plane.urdf", physicsClientId=client_id)
    _set_surface_friction(plane_id, terrain_config.friction, client_id)
    return TerrainBuildResult(primary_body_id=plane_id, body_ids=[plane_id])


def _build_slope_terrain(client_id: int, terrain_config: TerrainExperimentConfig) -> TerrainBuildResult:
    """构建斜坡。

    约定：
    - `slope_deg > 0` 表示沿 +x 方向上坡；
    - `slope_deg < 0` 表示沿 +x 方向下坡。
    """

    slope_rad = radians(float(terrain_config.slope_deg))
    slope_length = 6.0
    slope_width = 2.0
    slope_thickness = 0.10

    collision_shape = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[0.5 * slope_length, 0.5 * slope_width, 0.5 * slope_thickness],
        physicsClientId=client_id,
    )
    visual_shape = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.5 * slope_length, 0.5 * slope_width, 0.5 * slope_thickness],
        rgbaColor=[0.65, 0.65, 0.70, 1.0],
        physicsClientId=client_id,
    )

    # 使坡面在原点附近穿过 z=0，便于机器人从起始位置进入地形。
    base_z = -0.5 * slope_thickness * cos(slope_rad)
    slope_id = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual_shape,
        basePosition=[0.0, 0.0, base_z],
        baseOrientation=p.getQuaternionFromEuler([0.0, -slope_rad, 0.0]),
        physicsClientId=client_id,
    )
    _set_surface_friction(slope_id, terrain_config.friction, client_id)
    return TerrainBuildResult(primary_body_id=slope_id, body_ids=[slope_id])


def _build_stairs_terrain(client_id: int, terrain_config: TerrainExperimentConfig) -> TerrainBuildResult:
    """构建规则台阶。"""

    body_ids: List[int] = []

    base_half_extents = [2.0, 1.2, 0.05]
    base_collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=base_half_extents,
        physicsClientId=client_id,
    )
    base_visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=base_half_extents,
        rgbaColor=[0.70, 0.70, 0.72, 1.0],
        physicsClientId=client_id,
    )
    base_body = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=base_collision,
        baseVisualShapeIndex=base_visual,
        basePosition=[0.0, 0.0, -base_half_extents[2]],
        physicsClientId=client_id,
    )
    _set_surface_friction(base_body, terrain_config.friction, client_id)
    body_ids.append(base_body)

    stair_height = max(0.0, float(terrain_config.stair_height))
    stair_count = max(0, int(terrain_config.stair_count))
    step_depth = 0.28
    step_width = 1.2
    stair_start_x = 0.40

    for step_index in range(stair_count):
        top_height = (step_index + 1) * stair_height
        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * step_depth, 0.5 * step_width, 0.5 * top_height],
            physicsClientId=client_id,
        )
        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5 * step_depth, 0.5 * step_width, 0.5 * top_height],
            rgbaColor=[0.62, 0.62, 0.68, 1.0],
            physicsClientId=client_id,
        )
        step_body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[stair_start_x + step_depth * (step_index + 0.5), 0.0, 0.5 * top_height],
            physicsClientId=client_id,
        )
        _set_surface_friction(step_body, terrain_config.friction, client_id)
        body_ids.append(step_body)

    return TerrainBuildResult(primary_body_id=base_body, body_ids=body_ids)


def _build_rough_terrain(client_id: int, terrain_config: TerrainExperimentConfig) -> TerrainBuildResult:
    """构建随机粗糙地面，优先使用 heightfield。"""

    rows = int(terrain_config.rough_rows)
    cols = int(terrain_config.rough_cols)
    rough_height = max(0.0, float(terrain_config.rough_height))
    cell_size = 0.08

    rng = np.random.default_rng(0)
    height_data = rng.uniform(-rough_height, rough_height, size=(rows, cols))

    # 在中心附近留出一块平整起步区域，避免机器人一开始就站在尖峰上。
    center_row = rows // 2
    center_col = cols // 2
    flat_radius = 3
    row_slice = slice(max(0, center_row - flat_radius), min(rows, center_row + flat_radius + 1))
    col_slice = slice(max(0, center_col - flat_radius), min(cols, center_col + flat_radius + 1))
    height_data[row_slice, col_slice] = 0.0

    collision_shape = p.createCollisionShape(
        shapeType=p.GEOM_HEIGHTFIELD,
        meshScale=[cell_size, cell_size, 1.0],
        heightfieldTextureScaling=1.0,
        heightfieldData=height_data.reshape(-1).tolist(),
        numHeightfieldRows=rows,
        numHeightfieldColumns=cols,
        physicsClientId=client_id,
    )
    visual_shape = p.createVisualShape(
        shapeType=p.GEOM_HEIGHTFIELD,
        meshScale=[cell_size, cell_size, 1.0],
        physicsClientId=client_id,
    )

    terrain_body = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual_shape,
        basePosition=[-0.5 * rows * cell_size, -0.5 * cols * cell_size, 0.0],
        physicsClientId=client_id,
    )
    _set_surface_friction(terrain_body, terrain_config.friction, client_id)
    return TerrainBuildResult(primary_body_id=terrain_body, body_ids=[terrain_body])


def _set_surface_friction(body_id: int, friction: float, client_id: int) -> None:
    """设置地形刚体的摩擦系数。"""

    p.changeDynamics(
        bodyUniqueId=body_id,
        linkIndex=-1,
        lateralFriction=float(friction),
        physicsClientId=client_id,
    )


__all__ = [
    "TerrainBuildResult",
    "build_terrain",
]
