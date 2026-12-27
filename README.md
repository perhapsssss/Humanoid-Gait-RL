# Humanoid gait control in PyBullet

An undergraduate simulation project exploring a practical question for residual reinforcement learning. **When the policy outputs zero, does the robot reproduce the original controller?** The model has 12 actuated leg joints and a fixed upper-body structure. The policy adjusts eight hip and ankle targets after stabilization.

![Measured forward displacement, base height, roll and pitch over ten simulated seconds](docs/sample/teacher.svg)

## Reproduce the flat-ground check

Run from the repository root on Linux x86-64 with CPython 3.11. The default demo uses PyBullet DIRECT and needs only NumPy and PyBullet.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python -m examples.smoke
```

Inspect `outputs/smoke/summary.json` and `outputs/smoke/teacher.csv`. The [reference JSON](docs/sample/summary.json) and [201 trajectory samples](docs/sample/teacher.csv) include the terminal state. The original controller also writes a timestamped CSV under `pure_mpc_baseline/outputs/`.

## What happened in 10 simulated seconds?

One flat episode per row, no pushes, commanded speed 0.010 m/s. Peaks are absolute base angles. All three runs reached the 200-cycle cap.

| Controller | Forward Δx | Final height | Peak roll | Peak pitch |
| --- | ---: | ---: | ---: | ---: |
| Preview + IK teacher | 30.71 mm | 711.22 mm | 3.01° | 1.08° |
| Same teacher through the zero-action wrapper | 30.71 mm | 711.22 mm | 3.01° | 1.08° |
| [PPO after one update](docs/sample/ppo.txt), seed 0 | 65.12 mm | 710.56 mm | 2.37° | 1.23° |

The teacher averaged **3.07 mm/s** over the full window, including startup, versus a 10 mm/s command. Both controllers fell short of 100 mm. PPO replay had a larger pitch peak. One 256-transition training run on this same task checks training, saving and replay only. It cannot establish an improvement or robustness.

**Debugging the control clock.** At the original revision, the zero-action wrapper traveled 4.96 mm farther than the teacher. Reset and the first action both advanced the preview and pelvis filters at time zero. [The wrapper](mpc_guided_drl/residual_env.py) now reuses the initial command. [Regression tests](tests/test_gait.py) check the update count and compare the two summaries.

## Follow a control cycle

1. [Schedule support and footsteps](pure_mpc_baseline/gait_scheduler.py) from the speed command. Generate [swing targets](pure_mpc_baseline/foot_trajectory.py) and a zero moment point reference.
2. [Preview control](pure_mpc_baseline/preview_controller.py) rolls a simplified sagittal inverted pendulum forward. The historical name *Pure MPC* refers to this preview heuristic. It uses no constrained QP solver. A small filtered pelvis command feeds [leg IK](pure_mpc_baseline/robot_kinematics.py).
3. [Stabilize](pure_mpc_baseline/stabilizer.py) with roll and pitch feedback. The optional [residual policy](mpc_guided_drl/action_wrapper.py) adds smoothed corrections to hip and ankle roll and pitch. PyBullet tracks the joint positions on the [URDF](model_and_tests/humanoid_12dof_fullbody.urdf).
4. Base motion, joint states and teacher references feed the [next observation](mpc_guided_drl/observation_builder.py). The [reward](mpc_guided_drl/reward_design.py) drives PPO during training.

The separate [BC branch](mpc_guided_bc_ppo/collect_mpc_expert_dataset.py) records eight absolute teacher joint targets for imitation. The [terrain experiments](terrain_disturbance_validation/) and BC warm start are outside this benchmark. No expert dataset or pretrained weights ship here.

## Verify or extend

```bash
python -m pip install pytest==8.4.2
python -m pytest
```

See the [CPU training and evaluation protocol](docs/reproducibility.md) for replay, plotting and limits. [中文代码导览](docs/mainline_manifest.md) · [Artifact policy](docs/artifacts.md) · [License](LICENSE)

仅仿真。零残差用于检查控制链一致性，短训练只验证流程。未验证真机、泛化或长期稳定性。
