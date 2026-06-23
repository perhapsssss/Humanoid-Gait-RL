# terrain_disturbance_validation 使用说明

## 1. 目录定位

`terrain_disturbance_validation` 是毕业设计地形与扰动验证的统一场景验证目录。

这一阶段的目标不是重写控制器，而是把以下两类实验统一包装到一个外层评估框架里：

- 多地形验证
- 外力扰动验证

本目录只负责：

- 场景配置
- 地形构建
- 统一评估入口
- 批量 benchmark
- CSV 输出

本目录不会修改：

- [pure_mpc_baseline](../pure_mpc_baseline)
- [mpc_guided_drl](../mpc_guided_drl)

说明：GitHub 工作副本默认不包含 checkpoint。所有 `--checkpoint` 示例路径都需要先通过训练脚本生成对应模型，或手动把模型文件放到本地 `mpc_guided_drl/checkpoints/` 中。

---

## 2. 文件作用

### `terrain_disturbance_validation/terrain_config.py`

作用：

- 定义地形与扰动验证统一实验配置 `TerrainExperimentConfig`
- 同时描述：
  - 地形类型与参数
  - 摩擦参数
  - 是否加扰动及其参数
  - 单次实验最大步数

支持的地形类型：

- `flat`
- `slope`
- `stairs`
- `rough`

---

### `terrain_disturbance_validation/terrain_types.py`

作用：

- 提供标准地形配置工厂函数

主要函数：

- `create_flat_config()`
- `create_slope_config(slope_deg)`
- `create_stairs_config(stair_height, stair_count)`
- `create_rough_config(rough_height)`

---

### `terrain_disturbance_validation/terrain_builder.py`

作用：

- 在 PyBullet 中构建地形与扰动验证地形

当前支持：

- `flat`：平地
- `slope`：斜坡，支持正负角度
- `stairs`：规则台阶
- `rough`：随机粗糙地面，优先使用 heightfield

说明：

- 这是地形层，不包含控制器逻辑
- 主要供统一评估入口调用

---

### `terrain_disturbance_validation/evaluate_terrain_case.py`

作用：

- 地形与扰动验证统一单场景评估入口
- 在指定地形 + 是否加扰动条件下，统一评估：
  - `pure_mpc`
  - `residual PPO deterministic`
  - `residual PPO stochastic`

核心函数：

- `evaluate_pure_mpc_terrain_case(...)`
- `evaluate_residual_terrain_case(...)`

说明：

- 优先复用已有的：
  - `pure_mpc_baseline`
  - `mpc_guided_drl/residual_env.py`
  - `mpc_guided_drl/run_trained_policy.py`
  - `mpc_guided_drl/evaluate_disturbance_recovery.py`
- 不重写控制器
- 不重写 PPO

---

### `terrain_disturbance_validation/run_terrain_benchmark.py`

作用：

- 批量运行地形与扰动验证实验
- 把“多地形 + 扰动”统一成一个 benchmark 脚本

支持比较的实验对象：

- `pure_mpc`
- `residual_deterministic`
- `residual_stochastic`

支持功能：

- 多次重复试验
- 汇总统计
- CSV 输出

---

## 3. 单场景评估脚本：evaluate_terrain_case.py

### 3.1 命令语法

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode MODE --terrain TERRAIN [--checkpoint CHECKPOINT] [--deterministic true|false] [--slope-deg X] [--stair-height H] [--stair-count N] [--rough-height R] [--push-force-x FX] [--push-force-y FY] [--push-start-step S] [--push-duration-steps D] [--max-steps N]
```

### 3.2 主要参数

- `--mode`
  - `pure_mpc` 或 `residual`
- `--checkpoint`
  - `residual` 模式下必须提供
- `--deterministic`
  - `residual` 模式下是否使用 deterministic 动作
  - 支持 `true / false`
- `--terrain`
  - `flat / slope / stairs / rough`
- `--slope-deg`
  - 斜坡角度
- `--stair-height`
  - 台阶高度
- `--stair-count`
  - 台阶数量
- `--rough-height`
  - 粗糙地形高度幅值
- `--push-force-x`
  - x 方向扰动力
- `--push-force-y`
  - y 方向扰动力
- `--push-start-step`
  - 扰动开始的控制步
- `--push-duration-steps`
  - 扰动持续的控制步数
- `--max-steps`
  - 单次 episode 最大控制步数

### 3.3 输出 summary

至少包括：

- `mode`
- `terrain_type`
- `slope_deg`
- `stair_height`
- `rough_height`
- `inject_push_disturbance`
- `survival_steps`
- `forward_distance`
- `final_height`
- `final_pitch_deg`
- `final_roll_deg`
- `max_abs_pitch_deg`
- `max_abs_roll_deg`
- `terminated_reason`

若开启扰动，还会额外输出：

- `disturbance_applied_step`
- `recovery_success`
- `recovery_steps`

### 3.4 PowerShell 示例

平地，无扰动，pure MPC：

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode pure_mpc --terrain flat --max-steps 200
```

平地，无扰动，residual deterministic：

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --deterministic true --terrain flat --max-steps 200
```

斜坡，无扰动：

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode pure_mpc --terrain slope --slope-deg 5 --max-steps 200
```

台阶，无扰动：

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --deterministic true --terrain stairs --stair-height 0.05 --stair-count 4 --max-steps 200
```

粗糙地面 + 扰动：

```powershell
python terrain_disturbance_validation/evaluate_terrain_case.py --mode residual --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --deterministic true --terrain rough --rough-height 0.02 --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --max-steps 200
```

---

## 4. 批量 benchmark 脚本：run_terrain_benchmark.py

### 4.1 命令语法

```powershell
python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint CHECKPOINT --num-trials N --terrain TERRAIN [--slope-deg X] [--stair-height H] [--stair-count N] [--rough-height R] [--push-force-x FX] [--push-start-step S] [--push-duration-steps D] [--max-steps N] [--include-stochastic] [--output-csv PATH]
```

### 4.2 主要参数

- `--checkpoint`
  - residual 模式使用的 checkpoint
- `--num-trials`
  - 每组重复试验次数
- `--terrain`
  - `flat / slope / stairs / rough`
- `--slope-deg`
  - 斜坡角度
- `--stair-height`
  - 台阶高度
- `--stair-count`
  - 台阶数量
- `--rough-height`
  - 粗糙地形高度幅值
- `--push-force-x`
  - x 方向扰动力
- `--push-start-step`
  - 扰动开始步
- `--push-duration-steps`
  - 扰动持续步数
- `--max-steps`
  - 单次 episode 最大步数
- `--include-stochastic`
  - 是否把 `residual_stochastic` 也纳入比较
- `--output-csv`
  - 若提供，则保存每次 trial 的 CSV

### 4.3 每次 trial 记录字段

- `trial_id`
- `mode`
- `terrain_type`
- `slope_deg`
- `stair_height`
- `rough_height`
- `inject_push_disturbance`
- `survival_steps`
- `forward_distance`
- `final_height`
- `max_abs_pitch_deg`
- `max_abs_roll_deg`
- `terminated_reason`
- `recovery_success`
- `recovery_steps`

### 4.4 最终统计输出

每组模式最终会输出：

- `mean_survival_steps`
- `mean_forward_distance`
- `mean_final_height`
- `mean_max_abs_pitch_deg`
- `mean_max_abs_roll_deg`
- `recovery_success_rate`
- `mean_recovery_steps`

### 4.5 PowerShell 示例

平地 + 扰动：

```powershell
python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain flat --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv terrain_disturbance_validation/results_flat_push.csv
```

斜坡无扰动：

```powershell
python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain slope --slope-deg 5 --max-steps 200 --output-csv terrain_disturbance_validation/results_slope.csv
```

台阶无扰动：

```powershell
python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain stairs --stair-height 0.05 --stair-count 4 --max-steps 200 --output-csv terrain_disturbance_validation/results_stairs.csv
```

粗糙地面 + 扰动：

```powershell
python terrain_disturbance_validation/run_terrain_benchmark.py --checkpoint mpc_guided_drl/checkpoints/residual_ppo_run2_best_deterministic.pt --num-trials 5 --terrain rough --rough-height 0.02 --push-force-x 35 --push-start-step 120 --push-duration-steps 1 --include-stochastic --output-csv terrain_disturbance_validation/results_rough_push.csv
```

---

## 5. 推荐使用顺序

建议按下面顺序使用地形与扰动验证脚本：

1. 先用 `evaluate_terrain_case.py` 做单场景验证
2. 确认某个地形/扰动配置能正常跑通
3. 再用 `run_terrain_benchmark.py` 做批量比较
4. 最后用 CSV 做结果整理、画图和论文统计

---

## 6. 一句话总结

如果第三阶段已经解决了“控制器能不能跑”的问题，那么地形与扰动验证解决的是“在不同场景下怎么统一包装、统一评估、统一对比”的问题。`terrain_disturbance_validation` 就是为这个目的服务的统一实验层。
