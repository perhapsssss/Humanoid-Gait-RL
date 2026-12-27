"""Fixed speed × impulse × step cap comparison. No training or sampling."""
import json
from pathlib import Path

import numpy as np

from mpc_guided_drl.residual_config import create_default_residual_config
from mpc_guided_drl.residual_env import ResidualMPCEnv
from pure_mpc_baseline.config import create_default_config

SPEEDS = (5, 10, 15)  # mm/s
GAIT = create_default_config().gait
WIDE_CAP = max(SPEEDS) / 1000 * (GAIT.t_ss + GAIT.t_ds)
PULSES = tuple(range(120, 124))  # zero-based control intervals


def episode(speed, push=False, cap=None, capture=None):
    cfg = create_default_residual_config()
    cfg.env.inject_push_disturbance = push
    cfg.env.push_start_step = PULSES[0]
    cfg.env.push_duration_steps = len(PULSES)
    cfg.env.push_force_x, cfg.env.push_force_y = 0.0, 35.0
    cfg.env.push_body_frame = True
    cfg.env.push_repeat_interval = 0
    env = ResidualMPCEnv(render=False, max_steps=200, target_vx=speed / 1000,
                         residual_config=cfg)
    try:
        env.reset(step_cap_m=cap)
        action = np.zeros(env.action_dim, dtype=np.float32)
        samples, applied = [], []
        while True:
            _, _, done, info = env.step(action)
            dx = (info["base_x"] - env.base_x_origin) * 1000
            samples.append((dx, info["roll_deg"], info["pitch_deg"], info["base_height"]))
            if info["disturbance_applied"]:
                applied.append(env.step_count - 1)
            if capture:
                capture(env, dx, info)
            if done:
                break
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite simulation sample")
        t = np.arange(1, len(samples) + 1) * GAIT.control_dt
        x, roll, pitch, z = np.asarray(samples).T
        return dict(command_mm_s=speed, push_steps=applied, push_enabled=push,
                    cap_mm=round(env.scheduler.nominal_step_length * 1000, 4),
                    cycles=len(t), end=info["terminated_reason"],
                    dx_mm=round(dx, 4), mean_mm_s=round(dx / t[-1], 4),
                    bias_mm_s=round(dx / t[-1] - speed, 4),
                    position_rmse_mm=round(np.mean((x - speed * t)**2)**0.5, 4),
                    peak_roll_deg=round(abs(roll).max(), 4),
                    peak_pitch_deg=round(abs(pitch).max(), 4),
                    min_height_m=round(z.min(), 5))
    finally:
        env.close()


def main():
    rows = [episode(speed, push, cap) for speed in SPEEDS
            for push in (False, True) for cap in (None, WIDE_CAP)]
    output = Path("outputs/benchmark.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
