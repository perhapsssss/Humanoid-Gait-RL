import numpy as np
import pytest

from examples.benchmark import GAIT, PULSES, WIDE_CAP, episode
from mpc_guided_drl.residual_env import ResidualMPCEnv


def test_step_cap_is_episode_local():
    env = ResidualMPCEnv(render=False)
    try:
        env.reset(step_cap_m=WIDE_CAP)
        assert env.scheduler.nominal_step_length == pytest.approx(0.0135)
        env.reset()
        assert env.scheduler.nominal_step_length == pytest.approx(0.006)
        for invalid in (0, -1, float("nan")):
            with pytest.raises(ValueError):
                env.reset(step_cap_m=invalid)
    finally:
        env.close()


def test_pulse_timing_and_tracking_metrics():
    errors = []

    def observe(env, dx, info):
        errors.append(dx - 10 * env.step_count * GAIT.control_dt)
        if info["disturbance_applied"]:
            assert info["disturbance_force"] == (0, 35, 0)

    row = episode(10, push=True, capture=observe)
    assert row["push_steps"] == list(PULSES) == [120, 121, 122, 123]
    assert row["cycles"] == 200
    assert row["end"] == "max_steps_reached"
    assert row["bias_mm_s"] == pytest.approx(errors[-1] / 10, abs=0.0001)
    assert row["position_rmse_mm"] == pytest.approx(np.linalg.norm(errors) / np.sqrt(200),
                                                    abs=0.0001)
