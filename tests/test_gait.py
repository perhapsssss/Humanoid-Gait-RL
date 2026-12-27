import shutil
from math import radians
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

from examples.smoke import run
from mpc_guided_drl.action_wrapper import build_default_action_spec, decode_action
from mpc_guided_drl.residual_env import ResidualMPCEnv
from pure_mpc_baseline.pybullet_runner import check_fall
from pure_mpc_baseline.preview_controller import PreviewController


def test_headless_trace_and_zero_equivalence(tmp_path, monkeypatch):
    # Keep the teacher's own timestamped log out of the working tree.
    model = Path(__file__).resolve().parents[1] / "model_and_tests"
    monkeypatch.chdir(tmp_path)
    shutil.copy(next(model.glob("*.urdf")), tmp_path)
    report = run(tmp_path)
    teacher = report["teacher"]
    assert teacher["terminated_reason"] == "max_steps_reached"
    assert teacher["survival_steps"] == 200
    for key, value in report["zero_residual"].items():
        if isinstance(value, float):
            assert value == pytest.approx(teacher[key], rel=0, abs=1e-8), key
        else:
            assert value == teacher[key]
    t, x, z, roll, pitch = np.loadtxt(tmp_path / "teacher.csv", delimiter=",",
                                     skiprows=1, unpack=True)
    np.testing.assert_allclose(t, np.arange(201) * 0.05)
    assert x[0] == 0
    assert x[-1] == pytest.approx(teacher["forward_distance"])
    assert z[-1] == pytest.approx(teacher["final_height"])
    for angles, key in [(roll, "max_abs_roll_deg"), (pitch, "max_abs_pitch_deg")]:
        assert np.max(np.abs(angles)) == pytest.approx(teacher[key])
    assert not p.isConnected()


def test_teacher_clock_and_residual_injection(monkeypatch):
    calls = []
    update = PreviewController.update

    def count(controller, *args, **kwargs):
        calls.append(controller)
        return update(controller, *args, **kwargs)

    monkeypatch.setattr(PreviewController, "update", count)
    env = ResidualMPCEnv(render=False, max_steps=2)
    try:
        for _ in range(2):
            calls.clear()
            observation, _ = env.reset()
            assert np.isfinite(observation).all()
            assert env.action_dim == 8
            _, _, done, info = env.step(np.zeros(8))
            assert not done and len(calls) == 1
            assert info["teacher_joint_targets"] == info["final_joint_targets"]
            _, _, done, info = env.step(np.full(8, 2.0))
            assert done and len(calls) == 2
            assert info["terminated_reason"] == "max_steps_reached"
            for name, target in info["final_joint_targets"].items():
                limit = 0.05 if name.endswith("_roll") else 0.06
                assert target - info["teacher_joint_targets"][name] == pytest.approx(0.2 * limit)
            with pytest.raises(RuntimeError):
                env.step(np.zeros(8))
    finally:
        env.close()


def test_action_dimension():
    with pytest.raises(ValueError):
        decode_action([0] * 7, build_default_action_spec())


@pytest.mark.parametrize("height,roll,pitch,fallen", [
    (0.71, 0, 0, False), (0.54, 0, 0, True),
    (0.71, -16, 0, True), (0.71, 0, 19, True),
])
def test_fall_conditions(height, roll, pitch, fallen):
    assert bool(check_fall((0, 0, height), radians(roll), radians(pitch), 15, 18, 0.55)) == fallen
