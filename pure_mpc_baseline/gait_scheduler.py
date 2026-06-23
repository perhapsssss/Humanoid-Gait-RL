"""pure MPC 步行 baseline 的 gait scheduler。

本调度器只管理高层时序、脚步目标和适合 preview 使用的简单 ZMP 参考。
它不依赖 Talos、Pinocchio 或任何旧项目代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple


LegName = Literal["left", "right"]
FootPose = Tuple[float, float, float]
ZmpBounds = Tuple[float, float]


@dataclass
class GaitState:
    """供其它 baseline 模块共享的公开 gait 状态。"""

    phase: str
    support_leg: LegName
    is_double_support: bool
    left_foot_start: FootPose
    right_foot_start: FootPose
    left_foot_target: FootPose
    right_foot_target: FootPose
    zmp_ref_seq: List[float]
    zmp_bounds_seq: List[ZmpBounds]
    support_blend: float


@dataclass
class _PlannerSnapshot:
    """内部可变快照，用于时间推进和 preview rollout。"""

    phase_kind: str
    phase_start_time: float
    step_index: int
    current_support_leg: LegName
    left_foot_pos: FootPose
    right_foot_pos: FootPose
    left_foot_start: FootPose
    right_foot_start: FootPose
    left_foot_target: FootPose
    right_foot_target: FootPose
    current_step_start_time: float
    last_step_length: float
    stop_requested_since: Optional[float]


class GaitScheduler:
    """用于慢速平地行走的左右交替 gait scheduler。"""

    def __init__(
        self,
        control_dt: float,
        t_ss: float,
        t_ds: float,
        t_init: float,
        t_end: float,
        nominal_step_length: float,
        nominal_step_width: float,
        preview_steps: int,
        zmp_front_bound: float,
        zmp_back_bound: float,
        initial_left_foot: Optional[FootPose] = None,
        initial_right_foot: Optional[FootPose] = None,
    ) -> None:
        self.control_dt = float(control_dt)
        self.t_ss = float(t_ss)
        self.t_ds = float(t_ds)
        self.t_init = float(t_init)
        self.t_end = float(t_end)
        self.nominal_step_length = float(nominal_step_length)
        self.nominal_step_width = float(nominal_step_width)
        self.preview_steps = max(1, int(preview_steps))
        self.zmp_front_bound = float(zmp_front_bound)
        self.zmp_back_bound = float(zmp_back_bound)

        half_width = 0.5 * self.nominal_step_width
        left_pose = initial_left_foot if initial_left_foot is not None else (0.0, half_width, 0.0)
        right_pose = initial_right_foot if initial_right_foot is not None else (0.0, -half_width, 0.0)
        self._left_nominal_y = float(left_pose[1])
        self._right_nominal_y = float(right_pose[1])

        self._state = _PlannerSnapshot(
            phase_kind="init_ds",
            phase_start_time=0.0,
            step_index=0,
            current_support_leg="left",
            left_foot_pos=left_pose,
            right_foot_pos=right_pose,
            left_foot_start=left_pose,
            right_foot_start=right_pose,
            left_foot_target=left_pose,
            right_foot_target=right_pose,
            current_step_start_time=0.0,
            last_step_length=0.0,
            stop_requested_since=None,
        )

    @property
    def current_step_index(self) -> int:
        """当前步计数。"""

        return self._state.step_index

    @property
    def current_support_leg(self) -> LegName:
        """当前支撑腿标签。"""

        return self._state.current_support_leg

    @property
    def left_foot_contact(self) -> FootPose:
        """当前左脚接触位姿。"""

        return self._state.left_foot_pos

    @property
    def right_foot_contact(self) -> FootPose:
        """当前右脚接触位姿。"""

        return self._state.right_foot_pos

    @property
    def current_step_start_time(self) -> float:
        """当前单支撑步开始的时间。"""

        return self._state.current_step_start_time

    def update(self, t: float, target_vx: float) -> GaitState:
        """将调度器推进到时间 `t`，并返回当前 gait 状态。

        调度器默认时间输入单调不减，这也符合 PyBullet 常见的仿真循环方式。
        """

        time_now = max(0.0, float(t))
        vx = max(0.0, float(target_vx))

        if vx > 1.0e-6:
            self._state.stop_requested_since = None
        elif self._state.stop_requested_since is None:
            self._state.stop_requested_since = time_now

        self._advance_snapshot_to_time(self._state, time_now, vx)

        zmp_ref_seq, zmp_bounds_seq = self._build_preview_sequences(time_now, vx)
        phase_name = self._phase_name(self._state.phase_kind)
        support_blend = self._support_blend(self._state, time_now)

        return GaitState(
            phase=phase_name,
            support_leg=self._state.current_support_leg,
            is_double_support=self._state.phase_kind != "ss",
            left_foot_start=self._state.left_foot_start,
            right_foot_start=self._state.right_foot_start,
            left_foot_target=self._state.left_foot_target,
            right_foot_target=self._state.right_foot_target,
            zmp_ref_seq=zmp_ref_seq,
            zmp_bounds_seq=zmp_bounds_seq,
            support_blend=support_blend,
        )

    def _build_preview_sequences(
        self,
        t: float,
        target_vx: float,
    ) -> Tuple[List[float], List[ZmpBounds]]:
        """对调度器做虚拟前滚，用于构建 preview horizon。"""

        preview_state = self._clone_snapshot(self._state)
        zmp_refs: List[float] = []
        zmp_bounds: List[ZmpBounds] = []

        for step in range(self.preview_steps):
            preview_time = t + step * self.control_dt
            self._advance_snapshot_to_time(preview_state, preview_time, target_vx)
            ref_x, bounds = self._compute_zmp_reference(preview_state, preview_time)
            zmp_refs.append(ref_x)
            zmp_bounds.append(bounds)

        return zmp_refs, zmp_bounds

    def _advance_snapshot_to_time(
        self,
        snapshot: _PlannerSnapshot,
        t: float,
        target_vx: float,
    ) -> None:
        """将 planner 快照推进到所有已完成相位之后。"""

        while True:
            phase_end_time = self._phase_end_time(snapshot)
            if t < phase_end_time - 1.0e-12:
                break
            if snapshot.phase_kind == "end_ds":
                break
            self._transition_phase(snapshot, phase_end_time, target_vx)

    def _phase_end_time(self, snapshot: _PlannerSnapshot) -> float:
        """返回当前相位的名义结束时间。"""

        if snapshot.phase_kind == "init_ds":
            return snapshot.phase_start_time + self.t_init
        if snapshot.phase_kind == "ss":
            return snapshot.phase_start_time + self.t_ss
        if snapshot.phase_kind == "ds":
            return snapshot.phase_start_time + self.t_ds
        return float("inf")

    def _transition_phase(
        self,
        snapshot: _PlannerSnapshot,
        transition_time: float,
        target_vx: float,
    ) -> None:
        """处理相位切换，并更新脚步规划。"""

        if snapshot.phase_kind == "init_ds":
            if target_vx > 1.0e-6:
                self._begin_single_support(snapshot, transition_time, target_vx)
            else:
                snapshot.phase_kind = "end_ds"
                snapshot.phase_start_time = transition_time
                snapshot.left_foot_start = snapshot.left_foot_pos
                snapshot.right_foot_start = snapshot.right_foot_pos
                snapshot.left_foot_target = snapshot.left_foot_pos
                snapshot.right_foot_target = snapshot.right_foot_pos
            return

        if snapshot.phase_kind == "ss":
            swing_leg = self._opposite_leg(snapshot.current_support_leg)
            if swing_leg == "left":
                snapshot.left_foot_pos = snapshot.left_foot_target
            else:
                snapshot.right_foot_pos = snapshot.right_foot_target

            snapshot.phase_kind = "ds"
            snapshot.phase_start_time = transition_time
            snapshot.left_foot_start = snapshot.left_foot_pos
            snapshot.right_foot_start = snapshot.right_foot_pos
            snapshot.left_foot_target = snapshot.left_foot_pos
            snapshot.right_foot_target = snapshot.right_foot_pos
            return

        if snapshot.phase_kind == "ds":
            next_support_leg = self._opposite_leg(snapshot.current_support_leg)
            snapshot.current_support_leg = next_support_leg

            should_stop = (
                target_vx <= 1.0e-6
                and snapshot.stop_requested_since is not None
                and transition_time >= snapshot.stop_requested_since + self.t_end
            )
            if should_stop:
                snapshot.phase_kind = "end_ds"
                snapshot.phase_start_time = transition_time
                snapshot.left_foot_start = snapshot.left_foot_pos
                snapshot.right_foot_start = snapshot.right_foot_pos
                snapshot.left_foot_target = snapshot.left_foot_pos
                snapshot.right_foot_target = snapshot.right_foot_pos
            else:
                self._begin_single_support(snapshot, transition_time, target_vx)

    def _begin_single_support(
        self,
        snapshot: _PlannerSnapshot,
        start_time: float,
        target_vx: float,
    ) -> None:
        """开始新的单支撑相位，并规划摆动脚目标。"""

        snapshot.phase_kind = "ss"
        snapshot.phase_start_time = start_time
        snapshot.current_step_start_time = start_time
        snapshot.step_index += 1

        snapshot.left_foot_start = snapshot.left_foot_pos
        snapshot.right_foot_start = snapshot.right_foot_pos

        step_length = self._compute_step_length(snapshot.last_step_length, target_vx)
        snapshot.last_step_length = step_length

        support_pose = self._foot_pose(snapshot, snapshot.current_support_leg)
        swing_leg = self._opposite_leg(snapshot.current_support_leg)
        target_x = support_pose[0] + step_length

        if swing_leg == "left":
            snapshot.left_foot_target = (target_x, self._left_nominal_y, snapshot.left_foot_pos[2])
            snapshot.right_foot_target = snapshot.right_foot_pos
        else:
            snapshot.right_foot_target = (target_x, self._right_nominal_y, snapshot.right_foot_pos[2])
            snapshot.left_foot_target = snapshot.left_foot_pos

    def _compute_step_length(self, previous_step_length: float, target_vx: float) -> float:
        """根据目标速度计算保守的前向步长。"""

        if target_vx <= 1.0e-6:
            return 0.0

        cycle_time = self.t_ss + self.t_ds
        desired = min(target_vx * cycle_time, self.nominal_step_length)

        if desired >= previous_step_length:
            return min(desired, previous_step_length + 0.030)
        return max(desired, previous_step_length - 0.050)

    def _compute_zmp_reference(
        self,
        snapshot: _PlannerSnapshot,
        t: float,
    ) -> Tuple[float, ZmpBounds]:
        """计算 x 方向 ZMP 参考及其可行边界。"""

        left_x = snapshot.left_foot_pos[0]
        right_x = snapshot.right_foot_pos[0]

        if snapshot.phase_kind in {"init_ds", "end_ds"}:
            ref_x = 0.5 * (left_x + right_x)
            lower = min(left_x - self.zmp_back_bound, right_x - self.zmp_back_bound)
            upper = max(left_x + self.zmp_front_bound, right_x + self.zmp_front_bound)
            return ref_x, (lower, upper)

        if snapshot.phase_kind == "ss":
            support_x = self._foot_pose(snapshot, snapshot.current_support_leg)[0]
            return support_x, (
                support_x - self.zmp_back_bound,
                support_x + self.zmp_front_bound,
            )

        current_support_x = self._foot_pose(snapshot, snapshot.current_support_leg)[0]
        next_support_x = self._foot_pose(snapshot, self._opposite_leg(snapshot.current_support_leg))[0]
        progress = self._clamp01((t - snapshot.phase_start_time) / max(self.t_ds, 1.0e-9))
        ref_x = (1.0 - progress) * current_support_x + progress * next_support_x
        lower = min(current_support_x - self.zmp_back_bound, next_support_x - self.zmp_back_bound)
        upper = max(current_support_x + self.zmp_front_bound, next_support_x + self.zmp_front_bound)
        return ref_x, (lower, upper)

    def _support_blend(self, snapshot: _PlannerSnapshot, t: float) -> float:
        """返回一个 [0, 1] 支撑融合量，供后续模块在支撑切换时使用。"""

        if snapshot.phase_kind == "ds":
            return self._clamp01((t - snapshot.phase_start_time) / max(self.t_ds, 1.0e-9))
        if snapshot.phase_kind in {"init_ds", "end_ds"}:
            return 0.5
        return 0.0

    def _phase_name(self, phase_kind: str) -> str:
        """将内部相位标签映射成更易读的公开名称。"""

        if phase_kind == "init_ds":
            return "double_support_init"
        if phase_kind == "ss":
            return "single_support"
        if phase_kind == "ds":
            return "double_support_transfer"
        return "double_support_end"

    def _clone_snapshot(self, snapshot: _PlannerSnapshot) -> _PlannerSnapshot:
        """为 preview rollout 创建一个轻量快照副本。"""

        return _PlannerSnapshot(
            phase_kind=snapshot.phase_kind,
            phase_start_time=snapshot.phase_start_time,
            step_index=snapshot.step_index,
            current_support_leg=snapshot.current_support_leg,
            left_foot_pos=snapshot.left_foot_pos,
            right_foot_pos=snapshot.right_foot_pos,
            left_foot_start=snapshot.left_foot_start,
            right_foot_start=snapshot.right_foot_start,
            left_foot_target=snapshot.left_foot_target,
            right_foot_target=snapshot.right_foot_target,
            current_step_start_time=snapshot.current_step_start_time,
            last_step_length=snapshot.last_step_length,
            stop_requested_since=snapshot.stop_requested_since,
        )

    def _foot_pose(self, snapshot: _PlannerSnapshot, leg: LegName) -> FootPose:
        """按腿名称访问对应足端位姿。"""

        return snapshot.left_foot_pos if leg == "left" else snapshot.right_foot_pos

    def _opposite_leg(self, leg: LegName) -> LegName:
        """返回对侧腿名称。"""

        return "right" if leg == "left" else "left"

    def _clamp01(self, value: float) -> float:
        """将标量截断到 [0, 1] 区间。"""

        return max(0.0, min(1.0, value))


if __name__ == "__main__":
    scheduler = GaitScheduler(
        control_dt=0.05,
        t_ss=0.60,
        t_ds=0.12,
        t_init=1.00,
        t_end=1.00,
        nominal_step_length=0.08,
        nominal_step_width=0.16,
        preview_steps=20,
        zmp_front_bound=0.08,
        zmp_back_bound=0.05,
    )

    sample_times = [0.0, 0.5, 1.0, 1.3, 1.7, 2.0, 2.5, 3.1]
    target_vx = 0.05

    for t_now in sample_times:
        state = scheduler.update(t_now, target_vx)
        print(
            f"t={t_now:>4.2f}s | support={state.support_leg:>5s} | "
            f"phase={state.phase:<24s} | ds={state.is_double_support!s:<5s} | "
            f"L_target={state.left_foot_target} | R_target={state.right_foot_target}"
        )
