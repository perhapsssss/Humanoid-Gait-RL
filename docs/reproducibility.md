# CPU reproduction protocol

Start with the [quick start](../README.md) in a fresh checkout. Commands assume the repository root because the original runner searches for the URDF relative to the working directory. Run one simulation per process at a time. Keep separate working directories for concurrent experiments.

## Teacher and controls

```bash
python -m pure_mpc_baseline.test_mpc_walk --max-steps 200 --target-vx 0.01
python -m mpc_guided_drl.evaluate_residual_ppo --max-steps 200 --random
```

The GUI is opt-in with `--render`. The interactive scripts under model_and_tests also need a display. The random diagnostic uses uniform normalized actions in [-0.6, 0.6] with seed 0. It checks sensitivity only. The zero-action control is the relevant comparison for checking teacher equivalence.

The fixed demo runs after 120 settling ticks at 240 Hz. Each 50 ms command spans 12 physics ticks. The scheduler starts with 1 s of double support. Forward distance is final minus settled base x in metres. The trajectory uses pre-action samples plus the final state. Teacher maxima include reset and post-action states. Residual maxima use post-action samples. The reset angles were smaller than both peaks here. A fall ends a run if absolute roll exceeds 15°, absolute pitch exceeds 18° or base height drops below 0.55 m. Survival counts executed control cycles, including a terminating cycle.

## Optional CPU training and replay

Reference machine used Linux x86-64, Intel Xeon Platinum 8573C, CPython 3.11.18, NumPy 1.26.4, PyBullet 3.2.7 and PyTorch 2.6.0+cpu. Use a locally generated checkpoint. The trainer seeds NumPy and PyTorch with 0. The command below collects 256 transitions for one PPO update with four optimization epochs. The last checkpoint is selected without ranking. No held-out evaluation was performed.

```bash
python -m pip install torch==2.6.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m mpc_guided_drl.train_residual_ppo --total-timesteps 256 --save-path outputs/smoke.pt
python -m mpc_guided_drl.run_trained_policy --checkpoint outputs/smoke_last.pt --max-steps 200
```

The [captured output](sample/ppo.txt) uses a relative checkpoint path. Replay is deterministic by default and restores the training configuration. For comparisons keep the command, terrain, push schedule, termination thresholds and horizon fixed. The flat configuration clips normalized actions to ±1 and scales to ±0.05 rad for roll and ±0.06 rad for pitch. Each applied correction blends 20% new and 80% previous. Re-evaluate old checkpoints after the reset fix. For a performance study, repeat training with independent seeds and evaluate on held-out disturbances, reporting falls and tracking error alongside distance. Simulation and training can vary across builds.

## Plot and full environment

```bash
python -m pip install matplotlib==3.10.3
python -m examples.plot
```

This reads the demo CSV and writes `outputs/smoke/teacher.svg`. The checked-in SVG uses this command. To include the remaining research dependencies after installing CPU PyTorch, run the following.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest
```

## 中文验收

先在仓库根目录按首页运行。检查两个回合是否达到 200 个控制周期，再核对位移、终态和姿态峰值。测试比较同一机器上的两条路径，跨平台浮点结果可能略有差异。图中是基座运动，不能据此推断足底无滑移。需要原论文的结果时，还要取得对应权重、数据、配置和日志。

## Step cap experiment

Run the [benchmark](../examples/benchmark.py) with the quick-start environment. It writes `outputs/benchmark.json`. The default and wider settings use the same zero-action residual environment. Reset optionally changes the scheduler cap before constructing the first preview. The override expires on reset. No training or random action is involved.

- Cross 5, 10 and 15 mm/s with two caps and pulses on/off. Flat plane, identical nominal reset and settling, 200 cycles maximum. All summaries use post-action samples, starting at 0.05 s.
- The existing force hook runs once before 12 physics substeps. At zero-based control indices 120–123 it applies 35 N along local +Y at the base origin. Each pulse lasts one physics tick (1/240 s). The sum of the impulse magnitudes is 0.583 N·s. This sparse input is much smaller than holding 35 N continuously for 0.2 s.
- Mean speed is settled-to-final displacement divided by elapsed time. Bias is mean speed minus command. Position RMSE is the square root of the mean squared difference between displacement and command × time. The [JSON](sample/benchmark.json) retains raw summaries through termination even for a fall. Compare survival before tracking. Neither base displacement nor a scheduled swing demonstrates foot clearance.
- The original cap completed 6/6 and the wider cap 5/6. The wider setting with pulses at 15 mm/s crossed the pitch limit at cycle 194. Minimum base height was 0.677 m and peak absolute roll was 3.06°. The test stops on the threshold crossing, before ground impact. One pulse direction and timing cannot isolate the failure mechanism.

### Rebuild the visual evidence

```bash
python -m pip install Pillow==13.0.0 matplotlib==3.10.3
python -m examples.replay
python -m examples.plot_comparison
```

The [renderer](../examples/replay.py) makes two fresh PyBullet TinyRenderer runs with identical fixed cameras. The GIF pairs post-step images by control tick, from 5.5 s through 9.7 s in this run. Playback is 10 fps with a 1.2 s hold on the final frame. PULSE labels mark sampled intervals containing a force call. Both the GIF and [plot](../examples/plot_comparison.py) use measured base state. Inspect `outputs/comparison.gif`, `outputs/replay.json` and `outputs/pulse.svg`. Match replay summaries to the last two benchmark rows on the same build. Different contact numerics can change termination timing.
