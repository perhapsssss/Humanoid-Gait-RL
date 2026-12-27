# Humanoid gait control in PyBullet

**How much forward tracking can a 12-DOF biped gain before it loses balance?** This undergraduate simulation project tests one change to a preview controller’s step-length limit. The original setting finished six short trials. The wider setting tracked faster commands more closely on level ground, then tipped forward in one lateral pulse trial.

![Two synchronized PyBullet runs with the same lateral pulses. The wider step cap crosses the pitch limit at 9.7 seconds.](docs/sample/comparison.gif)

*15 mm/s command, zero residual. Left uses the original 6 mm cap. Right uses 13.5 mm. Four lateral pulses start at 6 s. The clip ends when pitch crosses 18° on the right. The left run continued to 10 s.*

```text
Speed → support schedule → foot targets + ZMP preview → pelvis reference
                                  ↓                            ↓
                                  └─────────→ leg IK ←─────────┘
                                                ↓
Base feedback ───────────────────────────→ stabilization
                                                ↓
Optional PPO → bounded hip/ankle corrections → sum → PyBullet
```

## Run the headless demo

From the repository root on Linux x86-64 with CPython 3.11, run the paired control check and the 12-case experiment. Neither needs a checkpoint or a display.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python -m examples.smoke
python -m examples.benchmark
```

[Regenerate the GIF and figures](docs/reproducibility.md#step-cap-experiment) · [All 12 records](docs/sample/benchmark.json) · [Regression tests](tests/test_gait.py)

## Changing just the step-length limit

The [scheduler](pure_mpc_baseline/gait_scheduler.py) requests the smaller of speed × 0.9 s and the step cap. At 15 mm/s that gives 13.5 mm before clipping. That value is the only alternative tested. At 5 mm/s neither limit should bind, so the two runs provide a control.

| Command (mm/s) | Lateral pulses | Mean speed (mm/s) | Position RMSE (mm) | Peak pitch (°) | End |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 5 | Off | 3.87 / 3.87 | 13.92 / 13.92 | 1.05 / 1.05 | Both 10 s |
| 5 | On | 3.69 / 3.69 | 14.11 / 14.11 | 1.05 / 1.05 | Both 10 s |
| 10 | Off | 3.07 / 7.80 | 38.36 / 25.61 | 1.08 / 3.71 | Both 10 s |
| 10 | On | 5.23 / 7.71 | 37.87 / 26.98 | 1.78 / 3.71 | Both 10 s |
| 15 | Off | 4.81 / 16.45 | 66.54 / 18.97 | 1.30 / 1.85 | Both 10 s |
| 15 | On | 4.74 / **fall** | 65.87 / **fall** | 1.28 / 20.30 | 10 s / 9.7 s |

Each pair reads **6 mm / 13.5 mm**. RMSE measures base displacement error against commanded speed × elapsed time, including startup. Each condition ran once. The last row excludes the failed run from tracking comparisons because the base moved forward as the body tipped.

![The wider setting reaches 364 mm as pitch rises sharply through the termination threshold. The default stays upright but lags the reference.](docs/sample/pulse.svg)

**The 6 mm cap remains the default.** At 10 mm/s without pulses, the wider setting reduced position RMSE by 12.75 mm but raised peak pitch from 1.08° to 3.71°. The failure at 15 mm/s warrants checking foot contact and slip over more disturbance timings before changing the controller. This test cannot establish a stable speed range.

## Does zero residual reproduce the teacher?

![Measured forward displacement, base height, roll and pitch over ten simulated seconds](docs/sample/teacher.svg)

Inspect `outputs/smoke/summary.json` and `outputs/smoke/teacher.csv`. The [reference JSON](docs/sample/summary.json) and [201 trajectory samples](docs/sample/teacher.csv) include the terminal state. The original controller also writes a timestamped CSV under `pure_mpc_baseline/outputs/`.

### Separate PPO smoke test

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
