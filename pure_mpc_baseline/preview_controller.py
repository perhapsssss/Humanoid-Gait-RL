"""用于 pure MPC baseline 的 preview 风格 CoM/ZMP 参考生成器。

第一阶段只重点处理 sagittal（x）方向。实现上刻意保持轻量，
目的是先在 PyBullet 中稳定跑通，同时保留清晰的有限时域 preview 结构。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log10, sqrt
from typing import List, Optional, Sequence, Tuple


@dataclass
class PreviewControllerParams:
    """preview 风格控制器的参数集合。"""

    dt: float
    com_height: float
    gravity: float
    preview_time: float
    preview_steps: int
    Qe: float
    Qx_pos: float
    Qx_vel: float
    Qx_acc: float
    R: float


@dataclass
class PreviewOutput:
    """供 pelvis 与全身参考使用的控制器输出。"""

    com_x_ref: float
    com_vx_ref: float
    zmp_x_cmd: float
    com_ref_seq: List[float]
    zmp_ref_seq: List[float]


def make_com_reference(
    current_x: float,
    target_vx: float,
    dt: float,
    horizon: int,
) -> List[float]:
    """在 preview horizon 上生成简单的前向 CoM 位置参考。"""

    n_steps = max(1, int(horizon))
    x_ref = float(current_x)
    vx_target = float(target_vx)
    refs: List[float] = []

    for _ in range(n_steps):
        x_ref += vx_target * float(dt)
        refs.append(x_ref)

    return refs


class PreviewController:
    """基于简化 LIPM rollout 的 preview 风格 sagittal 控制器。

    说明：
    - 第一阶段只主动控制 x 通道。
    - 之所以称为 preview，是因为每次更新都会使用完整的 `zmp_ref_seq`
      horizon，而不是只看一步参考。
    - 当前实现故意不走完整 QP 或 Riccati 推导，但保留了后续扩展成
      更严格 MPC 的清晰接口。
    """

    def __init__(self, params: PreviewControllerParams) -> None:
        self.params = params
        self._omega = sqrt(self.params.gravity / max(self.params.com_height, 1.0e-6))
        self._damping_gain = 2.0 * 0.6 * self._omega
        self._com_x_ref = 0.0
        self._com_vx_ref = 0.0
        self._zmp_x_cmd = 0.0
        self._initialized = False

    def reset(self, initial_com_x: float, initial_com_vx: float) -> None:
        """重置内部参考状态。"""

        self._com_x_ref = float(initial_com_x)
        self._com_vx_ref = float(initial_com_vx)
        self._zmp_x_cmd = float(initial_com_x)
        self._initialized = True

    def update(
        self,
        current_com_x: float,
        current_com_vx: float,
        zmp_ref_seq: Sequence[float],
        com_ref_seq: Optional[Sequence[float]] = None,
        vel_ref_seq: Optional[Sequence[float]] = None,
    ) -> PreviewOutput:
        """结合当前状态和 preview horizon 推进一步控制器。"""

        if not self._initialized:
            self.reset(initial_com_x=current_com_x, initial_com_vx=current_com_vx)

        horizon = max(1, self.params.preview_steps)
        zmp_seq = self._prepare_sequence(zmp_ref_seq, horizon, fill_value=current_com_x)

        if com_ref_seq is None:
            target_vx = self._estimate_target_velocity(zmp_seq)
            com_seq = make_com_reference(
                current_x=current_com_x,
                target_vx=target_vx,
                dt=self.params.dt,
                horizon=horizon,
            )
        else:
            com_seq = self._prepare_sequence(com_ref_seq, horizon, fill_value=current_com_x)

        if vel_ref_seq is None:
            vel_seq = self._make_velocity_sequence(com_seq, current_com_vx)
        else:
            vel_seq = self._prepare_sequence(vel_ref_seq, horizon, fill_value=current_com_vx)

        pred_x_seq, pred_v_seq = self._rollout_lipm(
            x0=float(current_com_x),
            v0=float(current_com_vx),
            zmp_seq=zmp_seq,
        )

        preview_target_x, preview_target_v = self._compute_preview_targets(
            pred_x_seq=pred_x_seq,
            pred_v_seq=pred_v_seq,
            com_seq=com_seq,
            vel_seq=vel_seq,
        )

        zmp_x_cmd = self._compute_zmp_command(
            current_com_x=float(current_com_x),
            current_com_vx=float(current_com_vx),
            preview_target_x=preview_target_x,
            preview_target_v=preview_target_v,
            first_zmp_ref=zmp_seq[0],
        )

        desired_acc = (
            self._omega * self._omega * (zmp_x_cmd - float(current_com_x))
            - self._damping_gain * float(current_com_vx)
        )
        model_x = (
            float(current_com_x)
            + self.params.dt * float(current_com_vx)
            + 0.5 * self.params.dt * self.params.dt * desired_acc
        )
        model_v = float(current_com_vx) + self.params.dt * desired_acc

        preview_blend = self._preview_blend()
        com_x_ref = (1.0 - preview_blend) * model_x + preview_blend * preview_target_x
        com_vx_ref = (1.0 - preview_blend) * model_v + preview_blend * preview_target_v

        self._com_x_ref = com_x_ref
        self._com_vx_ref = com_vx_ref
        self._zmp_x_cmd = zmp_x_cmd

        return PreviewOutput(
            com_x_ref=com_x_ref,
            com_vx_ref=com_vx_ref,
            zmp_x_cmd=zmp_x_cmd,
            com_ref_seq=com_seq,
            zmp_ref_seq=zmp_seq,
        )

    def _prepare_sequence(
        self,
        values: Sequence[float],
        horizon: int,
        fill_value: float,
    ) -> List[float]:
        """将 horizon 序列规范到固定 preview 长度。"""

        seq = [float(v) for v in values]
        if not seq:
            seq = [float(fill_value)]
        if len(seq) >= horizon:
            return seq[:horizon]
        return seq + [seq[-1]] * (horizon - len(seq))

    def _make_velocity_sequence(
        self,
        com_seq: Sequence[float],
        initial_vx: float,
    ) -> List[float]:
        """根据位置参考生成对应的速度参考序列。"""

        if len(com_seq) == 1:
            return [float(initial_vx)]

        vel_seq: List[float] = []
        prev_x = float(com_seq[0]) - float(initial_vx) * self.params.dt
        for x_ref in com_seq:
            vx_ref = (float(x_ref) - prev_x) / max(self.params.dt, 1.0e-9)
            vel_seq.append(vx_ref)
            prev_x = float(x_ref)
        return vel_seq

    def _estimate_target_velocity(self, zmp_seq: Sequence[float]) -> float:
        """根据 preview 的 ZMP 趋势估计一个保守前向速度。"""

        if len(zmp_seq) < 2:
            return 0.0

        travel = float(zmp_seq[-1]) - float(zmp_seq[0])
        total_time = max((len(zmp_seq) - 1) * self.params.dt, 1.0e-9)
        estimated_vx = 0.5 * travel / total_time
        return max(0.0, estimated_vx)

    def _rollout_lipm(
        self,
        x0: float,
        v0: float,
        zmp_seq: Sequence[float],
    ) -> Tuple[List[float], List[float]]:
        """在 preview horizon 上 rollout 一个简化离散 LIPM。"""

        x = float(x0)
        vx = float(v0)
        x_seq: List[float] = []
        vx_seq: List[float] = []

        for zmp_x in zmp_seq:
            acc = self._omega * self._omega * (float(zmp_x) - x) - self._damping_gain * vx
            x = x + self.params.dt * vx + 0.5 * self.params.dt * self.params.dt * acc
            vx = vx + self.params.dt * acc
            x_seq.append(x)
            vx_seq.append(vx)

        return x_seq, vx_seq

    def _compute_preview_targets(
        self,
        pred_x_seq: Sequence[float],
        pred_v_seq: Sequence[float],
        com_seq: Sequence[float],
        vel_seq: Sequence[float],
    ) -> Tuple[float, float]:
        """将模型 rollout 与目标参考融合成 preview 目标。"""

        weights = self._preview_weights(len(pred_x_seq))
        tracking_mix = self._tracking_mix()

        target_x = 0.0
        target_v = 0.0
        for w, pred_x, pred_v, ref_x, ref_v in zip(weights, pred_x_seq, pred_v_seq, com_seq, vel_seq):
            fused_x = (1.0 - tracking_mix) * float(pred_x) + tracking_mix * float(ref_x)
            fused_v = (1.0 - tracking_mix) * float(pred_v) + tracking_mix * float(ref_v)
            target_x += w * fused_x
            target_v += w * fused_v

        return target_x, target_v

    def _compute_zmp_command(
        self,
        current_com_x: float,
        current_com_vx: float,
        preview_target_x: float,
        preview_target_v: float,
        first_zmp_ref: float,
    ) -> float:
        """把 preview 目标转换成平滑的 ZMP 命令。"""

        kp, kv, acc_limit = self._feedback_gains()
        desired_acc = kp * (preview_target_x - current_com_x) + kv * (preview_target_v - current_com_vx)
        desired_acc = self._clamp(desired_acc, -acc_limit, acc_limit)

        zmp_feedback = current_com_x + (
            desired_acc + self._damping_gain * current_com_vx
        ) / (self._omega * self._omega)
        ref_mix = self._zmp_reference_mix()
        zmp_cmd = ref_mix * float(first_zmp_ref) + (1.0 - ref_mix) * zmp_feedback

        smooth = self._command_smoothing()
        zmp_cmd = smooth * self._zmp_x_cmd + (1.0 - smooth) * zmp_cmd

        corridor = 0.03
        lower = min(first_zmp_ref, zmp_feedback) - corridor
        upper = max(first_zmp_ref, zmp_feedback) + corridor
        return self._clamp(zmp_cmd, lower, upper)

    def _preview_weights(self, horizon: int) -> List[float]:
        """指数型权重，更强调较近的 preview 步。"""

        if horizon <= 0:
            return [1.0]

        decay = max(0.05, min(0.40, self.params.dt / max(self.params.preview_time, self.params.dt)))
        raw = [exp(-decay * i) for i in range(horizon)]
        total = sum(raw)
        return [value / total for value in raw]

    def _tracking_mix(self) -> float:
        """模型 rollout 与显式 CoM 参考之间的融合系数。"""

        pos_term = log10(max(self.params.Qx_pos, 1.0e-9) + 1.0)
        err_term = log10(max(self.params.Qe, 1.0e-9) + 1.0)
        mix = 0.25 + 0.08 * pos_term + 0.05 * err_term
        return self._clamp(mix, 0.25, 0.80)

    def _feedback_gains(self) -> Tuple[float, float, float]:
        """根据 preview 权重启发式生成反馈增益。"""

        pos_term = log10(max(self.params.Qx_pos, 1.0e-9) + 1.0)
        vel_term = log10(max(100.0 * self.params.Qx_vel, 1.0e-9) + 1.0)
        acc_term = max(self.params.Qx_acc, 1.0e-9)

        kp = self._clamp(1.0 + 0.8 * self._omega + 0.5 * pos_term, 0.8, 6.0)
        kv = self._clamp(0.5 + 0.4 * self._omega + 0.6 * vel_term, 0.3, 4.0)
        acc_limit = self._clamp(0.8 + 1.5 / (1.0 + 1000.0 * acc_term), 0.5, 4.0)
        return kp, kv, acc_limit

    def _zmp_reference_mix(self) -> float:
        """决定对第一个 ZMP preview 参考的跟随强度。"""

        mix = 0.20 + 0.70 * (self.params.R / (self.params.R + 1.0e-4))
        return self._clamp(mix, 0.20, 0.90)

    def _command_smoothing(self) -> float:
        """对 ZMP 命令做时间平滑。"""

        smooth = 0.40 + 0.30 * self._zmp_reference_mix()
        return self._clamp(smooth, 0.40, 0.85)

    def _preview_blend(self) -> float:
        """在一步模型更新与 preview 目标之间做融合。"""

        length_term = min(1.0, max(0.0, self.params.preview_steps / 60.0))
        blend = 0.15 + 0.20 * length_term + 0.10 * self._tracking_mix()
        return self._clamp(blend, 0.15, 0.45)

    def _clamp(self, value: float, lower: float, upper: float) -> float:
        """将标量截断到固定区间。"""

        return max(lower, min(upper, float(value)))


if __name__ == "__main__":
    params = PreviewControllerParams(
        dt=0.05,
        com_height=0.70,
        gravity=9.81,
        preview_time=2.0,
        preview_steps=20,
        Qe=1.0e6,
        Qx_pos=1.0,
        Qx_vel=1.0e-2,
        Qx_acc=1.0e-4,
        R=1.0e-6,
    )

    controller = PreviewController(params)
    controller.reset(initial_com_x=0.0, initial_com_vx=0.0)

    base_zmp_ref = [0.00] * 5 + [0.02] * 5 + [0.05] * 10 + [0.08] * 10
    current_x = 0.0
    current_vx = 0.0

    for step in range(12):
        start = min(step, len(base_zmp_ref) - 1)
        zmp_horizon = base_zmp_ref[start : start + params.preview_steps]
        output = controller.update(
            current_com_x=current_x,
            current_com_vx=current_vx,
            zmp_ref_seq=zmp_horizon,
        )

        print(
            f"step={step:02d} | "
            f"com_x_ref={output.com_x_ref:+.4f} | "
            f"com_vx_ref={output.com_vx_ref:+.4f} | "
            f"zmp_x_cmd={output.zmp_x_cmd:+.4f}"
        )

        current_x = output.com_x_ref
        current_vx = output.com_vx_ref
