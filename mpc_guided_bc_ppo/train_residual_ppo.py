"""MPC-guided residual PPO 最小训练脚本。

明确说明：
1. 这是 MPC-guided residual PPO。
2. 它不是纯 PPO gait learning。
3. PPO 只学习叠加在 pure MPC baseline 之后的小残差策略。

本脚本目标是先验证：
- ResidualMPCEnv 可以被标准 PPO 链路正确驱动；
- 策略能够在小残差范围内学习“尽量不破坏 baseline”；
- 后续可以自然扩展到“加入扰动恢复训练”。
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pybullet as p
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.residual_config import ResidualConfig, create_default_residual_config
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
except ImportError:
    from residual_config import ResidualConfig, create_default_residual_config
    from residual_env import ResidualMPCEnv


@dataclass
class PPOHyperParams:
    """训练脚本内部使用的保守 PPO 超参数。"""

    total_timesteps: int
    rollout_steps: int
    update_epochs: int
    batch_size: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    entropy_coef: float
    value_coef: float
    max_grad_norm: float
    eval_interval_updates: int
    eval_max_steps: int


@dataclass(frozen=True)
class CheckpointPaths:
    """三类 checkpoint 的路径集合。"""

    base_path: Path
    last_path: Path
    best_deterministic_path: Path
    best_stochastic_path: Path


SURVIVAL_CLOSE_THRESHOLD = 5
FORWARD_CLOSE_THRESHOLD = 0.01
STABILITY_TIE_EPSILON = 0.5


class ActorCritic(nn.Module):
    """最小连续动作 Actor-Critic 网络。

    设计选择：
    - 动作为连续 8 维 residual；
    - 采用 tanh-squashed Gaussian，天然限制动作到 [-1, 1]；
    - actor 最后一层零初始化，让初始策略尽量接近零残差。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, int] = (128, 128),
        init_log_std: float = -2.5,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)

        self.actor_body = self._build_mlp(self.obs_dim, hidden_sizes)
        self.actor_mean = nn.Linear(hidden_sizes[-1], self.action_dim)
        self.critic = self._build_mlp(self.obs_dim, hidden_sizes, output_dim=1)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), float(init_log_std)))

        self._init_parameters()

    def act(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """采样动作，并返回动作、对数概率、状态价值。"""

        mean, std = self._distribution_params(observations)
        normal = Normal(mean, std)
        raw_action = normal.rsample()
        action = torch.tanh(raw_action)
        log_prob = self._squashed_log_prob(normal, raw_action, action)
        value = self.get_value(observations)
        return action, log_prob, value

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """在 PPO update 时重算 log_prob、entropy 和 value。"""

        mean, std = self._distribution_params(observations)
        normal = Normal(mean, std)

        clipped_actions = torch.clamp(actions, -0.999999, 0.999999)
        raw_action = self._atanh(clipped_actions)
        log_prob = self._squashed_log_prob(normal, raw_action, clipped_actions)
        entropy = normal.entropy().sum(dim=-1)
        value = self.get_value(observations)
        return log_prob, entropy, value

    def get_value(self, observations: torch.Tensor) -> torch.Tensor:
        """估计状态价值。"""

        return self.critic(observations).squeeze(-1)

    def _distribution_params(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """构建 Gaussian 分布参数。"""

        features = self.actor_body(observations)
        mean = self.actor_mean(features)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    def _build_mlp(
        self,
        input_dim: int,
        hidden_sizes: Tuple[int, int],
        output_dim: Optional[int] = None,
    ) -> nn.Sequential:
        """构建简单 MLP。"""

        layers: List[nn.Module] = []
        last_dim = int(input_dim)
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.Tanh())
            last_dim = hidden_dim
        if output_dim is not None:
            layers.append(nn.Linear(last_dim, int(output_dim)))
        return nn.Sequential(*layers)

    def _init_parameters(self) -> None:
        """初始化网络参数。

        actor 的最后一层置零，是为了让训练起点更接近零残差一致性测试。
        """

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.constant_(module.bias, 0.0)

        nn.init.constant_(self.actor_mean.weight, 0.0)
        nn.init.constant_(self.actor_mean.bias, 0.0)

        critic_last = None
        for module in self.critic.modules():
            if isinstance(module, nn.Linear):
                critic_last = module
        if critic_last is not None:
            nn.init.orthogonal_(critic_last.weight, gain=1.0)

    def _squashed_log_prob(
        self,
        normal: Normal,
        raw_action: torch.Tensor,
        squashed_action: torch.Tensor,
    ) -> torch.Tensor:
        """计算 tanh-squashed Gaussian 的 log_prob。"""

        log_prob = normal.log_prob(raw_action) - torch.log(1.0 - squashed_action.pow(2) + 1.0e-6)
        return log_prob.sum(dim=-1)

    def _atanh(self, value: torch.Tensor) -> torch.Tensor:
        """数值稳定的 atanh。"""

        return 0.5 * (torch.log1p(value) - torch.log1p(-value))


class RolloutBuffer:
    """单环境 PPO rollout buffer。"""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device: torch.device) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = device

        self.observations = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.log_probs = np.zeros(self.capacity, dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.values = np.zeros(self.capacity, dtype=np.float32)
        self.advantages = np.zeros(self.capacity, dtype=np.float32)
        self.returns = np.zeros(self.capacity, dtype=np.float32)
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        done: float,
        value: float,
    ) -> None:
        """写入一步 rollout 数据。"""

        if self.size >= self.capacity:
            raise RuntimeError("RolloutBuffer 已满，不能继续写入。")

        index = self.size
        self.observations[index] = np.asarray(observation, dtype=np.float32)
        self.actions[index] = np.asarray(action, dtype=np.float32)
        self.log_probs[index] = float(log_prob)
        self.rewards[index] = float(reward)
        self.dones[index] = float(done)
        self.values[index] = float(value)
        self.size += 1

    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_done: float,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """使用 GAE 计算 advantage 和 return。"""

        gae = 0.0
        for index in reversed(range(self.size)):
            if index == self.size - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = float(last_value)
            else:
                next_non_terminal = 1.0 - float(self.dones[index])
                next_value = float(self.values[index + 1])

            delta = (
                float(self.rewards[index])
                + float(gamma) * next_value * next_non_terminal
                - float(self.values[index])
            )
            gae = delta + float(gamma) * float(gae_lambda) * next_non_terminal * gae
            self.advantages[index] = gae
            self.returns[index] = gae + float(self.values[index])

    def iter_minibatches(self, batch_size: int) -> Iterator[Dict[str, torch.Tensor]]:
        """按随机小批次迭代 rollout 数据。"""

        indices = np.arange(self.size)
        np.random.shuffle(indices)

        for start in range(0, self.size, int(batch_size)):
            batch_indices = indices[start : start + int(batch_size)]
            yield {
                "observations": torch.as_tensor(self.observations[batch_indices], device=self.device),
                "actions": torch.as_tensor(self.actions[batch_indices], device=self.device),
                "old_log_probs": torch.as_tensor(self.log_probs[batch_indices], device=self.device),
                "advantages": torch.as_tensor(self.advantages[batch_indices], device=self.device),
                "returns": torch.as_tensor(self.returns[batch_indices], device=self.device),
            }


def build_conservative_hyperparams(
    residual_cfg: ResidualConfig,
    total_timesteps: Optional[int] = None,
) -> PPOHyperParams:
    """从 residual 配置导出一套更保守的 PPO 超参数。

    目标不是“尽快学会走路”，而是先验证：
    - PPO 链路能跑；
    - residual 输出足够小；
    - 不会明显破坏 baseline。
    """

    training_cfg = residual_cfg.training

    effective_total_timesteps = int(training_cfg.total_timesteps if total_timesteps is None else total_timesteps)
    effective_rollout_steps = min(int(training_cfg.n_steps), 256)
    effective_batch_size = min(int(training_cfg.batch_size), 128, effective_rollout_steps)
    effective_learning_rate = min(float(training_cfg.learning_rate), 1.0e-4)
    effective_entropy_coef = min(float(training_cfg.entropy_coef), 1.0e-3)

    return PPOHyperParams(
        total_timesteps=max(1, effective_total_timesteps),
        rollout_steps=max(32, effective_rollout_steps),
        update_epochs=4,
        batch_size=max(32, effective_batch_size),
        learning_rate=effective_learning_rate,
        gamma=float(training_cfg.gamma),
        gae_lambda=float(training_cfg.gae_lambda),
        clip_range=float(training_cfg.clip_range),
        entropy_coef=effective_entropy_coef,
        value_coef=0.5,
        max_grad_norm=0.5,
        eval_interval_updates=10,
        eval_max_steps=200,
    )


def build_checkpoint_paths(base_save_path: str | Path) -> CheckpointPaths:
    """根据基础保存路径拆出三类 checkpoint 路径。

    例如：
    `mpc_guided_bc_ppo/checkpoints/residual_ppo_run2.pt`

    会自动生成：
    - `residual_ppo_run2_last.pt`
    - `residual_ppo_run2_best_deterministic.pt`
    - `residual_ppo_run2_best_stochastic.pt`
    """

    base_path = Path(base_save_path)
    if not base_path.suffix:
        base_path = base_path.with_suffix(".pt")

    suffix = base_path.suffix
    stem = base_path.stem

    return CheckpointPaths(
        base_path=base_path,
        last_path=base_path.with_name(f"{stem}_last{suffix}"),
        best_deterministic_path=base_path.with_name(f"{stem}_best_deterministic{suffix}"),
        best_stochastic_path=base_path.with_name(f"{stem}_best_stochastic{suffix}"),
    )


def select_policy_action(
    policy: ActorCritic,
    observation: np.ndarray,
    deterministic: bool,
) -> np.ndarray:
    """根据策略和当前观测选择动作。

    - `deterministic=True` 时使用 `tanh(mean)`。
    - `deterministic=False` 时使用采样动作。
    """

    policy_device = next(policy.parameters()).device
    observation_tensor = torch.as_tensor(
        np.asarray(observation, dtype=np.float32),
        dtype=torch.float32,
        device=policy_device,
    ).unsqueeze(0)

    with torch.no_grad():
        mean, std = policy._distribution_params(observation_tensor)
        if deterministic:
            raw_action = mean
        else:
            raw_action = Normal(mean, std).sample()
        action = torch.tanh(raw_action)

    return action.squeeze(0).cpu().numpy().astype(np.float32)


def read_env_base_state(env: ResidualMPCEnv) -> Dict[str, object]:
    """读取指定 ResidualMPCEnv 当前 episode 的 base state。

    这里显式指定 `physicsClientId`，避免多 client 干扰。
    """

    if env.episode is None:
        raise RuntimeError("ResidualMPCEnv episode 尚未初始化。")

    base_pos, base_orn = p.getBasePositionAndOrientation(
        env.episode.robot_id,
        physicsClientId=env.episode.client_id,
    )
    base_lin_vel, base_ang_vel = p.getBaseVelocity(
        env.episode.robot_id,
        physicsClientId=env.episode.client_id,
    )
    roll, pitch, yaw = p.getEulerFromQuaternion(base_orn)

    return {
        "base_pos": np.asarray(base_pos, dtype=float),
        "base_orn": np.asarray(base_orn, dtype=float),
        "base_lin_vel": np.asarray(base_lin_vel, dtype=float),
        "base_ang_vel": np.asarray(base_ang_vel, dtype=float),
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
    }


def build_episode_summary(
    initial_base_x: float,
    total_reward: float,
    survival_steps: int,
    terminated_reason: str,
    final_base_state: Dict[str, object],
    max_abs_pitch_deg: float,
    max_abs_roll_deg: float,
) -> Dict[str, float | str]:
    """统一构建策略回放/训练评估 summary。

    这是唯一可信的 summary 生成入口，供训练期评估和回放脚本共用。
    """

    final_x = float(final_base_state["base_pos"][0])
    final_height = float(final_base_state["base_pos"][2])
    final_pitch_deg = float(np.degrees(float(final_base_state["pitch"])))
    final_roll_deg = float(np.degrees(float(final_base_state["roll"])))

    return {
        "survival_steps": int(survival_steps),
        "episode_reward": float(total_reward),
        "forward_distance": final_x - float(initial_base_x),
        "final_x": final_x,
        "final_height": final_height,
        "final_pitch_deg": final_pitch_deg,
        "final_roll_deg": final_roll_deg,
        "max_abs_pitch_deg": max(float(max_abs_pitch_deg), abs(final_pitch_deg)),
        "max_abs_roll_deg": max(float(max_abs_roll_deg), abs(final_roll_deg)),
        "terminated_reason": str(terminated_reason),
    }


def evaluate_policy_once(
    policy: ActorCritic,
    residual_config: ResidualConfig,
    max_steps: Optional[int],
    deterministic: bool,
    render: bool = False,
) -> Dict[str, float | str]:
    """在训练脚本内部对当前策略做一次完整回放评估。

    该函数会：
    1. 创建 `ResidualMPCEnv`
    2. reset 环境
    3. 按 deterministic / stochastic 模式选动作
    4. 跑完一个 episode
    5. 返回与回放脚本风格一致的 summary
    """

    env = ResidualMPCEnv(
        render=render,
        max_steps=residual_config.env.max_steps if max_steps is None else int(max_steps),
        target_vx=residual_config.env.target_vx,
        residual_config=residual_config,
    )

    was_training = bool(policy.training)
    policy.eval()

    try:
        observation, _ = env.reset()
        initial_base_x = float(env.base_x_origin)
        total_reward = 0.0
        max_abs_pitch_deg = 0.0
        max_abs_roll_deg = 0.0
        last_info: Dict[str, Any] = {"terminated_reason": "not_started"}

        while True:
            action = select_policy_action(
                policy=policy,
                observation=np.asarray(observation, dtype=np.float32),
                deterministic=deterministic,
            )
            observation, reward, done, info = env.step(action)
            total_reward += float(reward)
            last_info = info
            post_state = read_env_base_state(env)
            post_pitch_deg = float(np.degrees(float(post_state["pitch"])))
            post_roll_deg = float(np.degrees(float(post_state["roll"])))
            max_abs_pitch_deg = max(max_abs_pitch_deg, abs(post_pitch_deg))
            max_abs_roll_deg = max(max_abs_roll_deg, abs(post_roll_deg))
            if done:
                break

        final_state = read_env_base_state(env)
        return build_episode_summary(
            initial_base_x=initial_base_x,
            total_reward=total_reward,
            survival_steps=env.step_count,
            terminated_reason=str(last_info.get("terminated_reason", "unknown")),
            final_base_state=final_state,
            max_abs_pitch_deg=max_abs_pitch_deg,
            max_abs_roll_deg=max_abs_roll_deg,
        )
    finally:
        if was_training:
            policy.train()
        env.close()


def is_better_deterministic(
    current_summary: Dict[str, float | str],
    best_summary: Optional[Dict[str, float | str]],
) -> bool:
    """判断当前 deterministic 评估是否优于历史 best。"""

    return _is_better_summary(current_summary, best_summary)


def is_better_stochastic(
    current_summary: Dict[str, float | str],
    best_summary: Optional[Dict[str, float | str]],
) -> bool:
    """判断当前 stochastic 评估是否优于历史 best。"""

    return _is_better_summary(current_summary, best_summary)


def _is_better_summary(
    current_summary: Dict[str, float | str],
    best_summary: Optional[Dict[str, float | str]],
) -> bool:
    """按保守优先级比较两个评估 summary。

    规则：
    1. survival_steps 越大越好；
    2. 若 survival_steps 差异 <= 5，则视为接近，比较 forward_distance；
    3. 若 forward_distance 差异 <= 0.01，则更偏好姿态峰值更小；
    4. 若仍然接近，则用 episode_reward 做最终平手决胜。
    """

    if best_summary is None:
        return True

    current_survival = int(current_summary["survival_steps"])
    best_survival = int(best_summary["survival_steps"])
    survival_diff = current_survival - best_survival
    if survival_diff > SURVIVAL_CLOSE_THRESHOLD:
        return True
    if survival_diff < -SURVIVAL_CLOSE_THRESHOLD:
        return False

    current_forward = float(current_summary["forward_distance"])
    best_forward = float(best_summary["forward_distance"])
    forward_diff = current_forward - best_forward
    if forward_diff > FORWARD_CLOSE_THRESHOLD:
        return True
    if forward_diff < -FORWARD_CLOSE_THRESHOLD:
        return False

    current_stability = float(current_summary["max_abs_pitch_deg"]) + float(current_summary["max_abs_roll_deg"])
    best_stability = float(best_summary["max_abs_pitch_deg"]) + float(best_summary["max_abs_roll_deg"])
    stability_diff = best_stability - current_stability
    if stability_diff > STABILITY_TIE_EPSILON:
        return True
    if stability_diff < -STABILITY_TIE_EPSILON:
        return False

    current_pitch = float(current_summary["max_abs_pitch_deg"])
    best_pitch = float(best_summary["max_abs_pitch_deg"])
    if current_pitch < best_pitch - 1.0e-6:
        return True
    if current_pitch > best_pitch + 1.0e-6:
        return False

    current_roll = float(current_summary["max_abs_roll_deg"])
    best_roll = float(best_summary["max_abs_roll_deg"])
    if current_roll < best_roll - 1.0e-6:
        return True
    if current_roll > best_roll + 1.0e-6:
        return False

    current_reward = float(current_summary.get("episode_reward", 0.0))
    best_reward = float(best_summary.get("episode_reward", 0.0))
    return current_reward > best_reward + 1.0e-6


def train_residual_ppo(
    total_timesteps: Optional[int] = None,
    save_path: str | Path = "mpc_guided_bc_ppo/checkpoints/residual_ppo.pt",
    resume_from: Optional[str | Path] = None,
    render: bool = False,
) -> Path:
    """训练一个最小 residual PPO 策略，并返回 last checkpoint 路径。"""

    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)

    device = torch.device("cpu")
    residual_cfg = create_default_residual_config()
    ppo_hparams = build_conservative_hyperparams(residual_cfg, total_timesteps=total_timesteps)

    env = ResidualMPCEnv(
        render=render,
        max_steps=residual_cfg.env.max_steps,
        target_vx=residual_cfg.env.target_vx,
        residual_config=residual_cfg,
    )

    checkpoint_paths = build_checkpoint_paths(save_path)
    checkpoint_paths.last_path.parent.mkdir(parents=True, exist_ok=True)

    observation, _ = env.reset()
    obs_dim = int(np.asarray(observation, dtype=np.float32).shape[0])
    action_dim = int(env.action_dim)

    policy = ActorCritic(obs_dim=obs_dim, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_hparams.learning_rate, eps=1.0e-5)

    global_step = 0
    update_index = 0

    current_observation = np.asarray(observation, dtype=np.float32)
    current_episode_reward = 0.0
    current_episode_steps = 0
    current_episode_initial_x = float(env.base_x_origin)
    current_episode_forward_distance = 0.0

    recent_episode_rewards: Deque[float] = deque(maxlen=10)
    recent_survival_steps: Deque[float] = deque(maxlen=10)
    recent_forward_distances: Deque[float] = deque(maxlen=10)
    latest_deterministic_summary: Optional[Dict[str, Any]] = None
    latest_stochastic_summary: Optional[Dict[str, Any]] = None
    latest_evaluation_summary: Optional[Dict[str, Any]] = None
    best_deterministic_summary: Optional[Dict[str, float | str]] = None
    best_stochastic_summary: Optional[Dict[str, float | str]] = None

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path
        if not resume_path.exists():
            raise FileNotFoundError(f"未找到 resume checkpoint: {resume_path}")

        resume_checkpoint = torch.load(resume_path, map_location=device)
        policy.load_state_dict(resume_checkpoint["model_state_dict"])

        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)

        training_config = resume_checkpoint.get("training_config", {})
        global_step = int(training_config.get("global_step", 0))
        update_index = int(training_config.get("update_index", 0))

        resume_evaluation_summary = resume_checkpoint.get("evaluation_summary")
        if isinstance(resume_evaluation_summary, dict):
            latest_evaluation_summary = dict(resume_evaluation_summary)
            deterministic_block = resume_evaluation_summary.get("deterministic")
            stochastic_block = resume_evaluation_summary.get("stochastic")
            if isinstance(deterministic_block, dict):
                latest_deterministic_summary = dict(deterministic_block)
            if isinstance(stochastic_block, dict):
                latest_stochastic_summary = dict(stochastic_block)

        best_deterministic_path = checkpoint_paths.best_deterministic_path
        best_stochastic_path = checkpoint_paths.best_stochastic_path

        if best_deterministic_path.exists():
            best_det_checkpoint = torch.load(best_deterministic_path, map_location=device)
            best_det_summary = best_det_checkpoint.get("evaluation_summary")
            if isinstance(best_det_summary, dict):
                best_deterministic_summary = dict(best_det_summary)

        if best_stochastic_path.exists():
            best_sto_checkpoint = torch.load(best_stochastic_path, map_location=device)
            best_sto_summary = best_sto_checkpoint.get("evaluation_summary")
            if isinstance(best_sto_summary, dict):
                best_stochastic_summary = dict(best_sto_summary)

        print(
            f"resume training=True | "
            f"resume_global_step={global_step} | "
            f"resume_update_index={update_index} | "
            f"resume_checkpoint={resume_path}"
        )
    else:
        print("resume training=False | starting_from_scratch=True")

    try:
        while global_step < ppo_hparams.total_timesteps:
            rollout_steps = min(ppo_hparams.rollout_steps, ppo_hparams.total_timesteps - global_step)
            buffer = RolloutBuffer(
                capacity=rollout_steps,
                obs_dim=obs_dim,
                action_dim=action_dim,
                device=device,
            )

            update_episode_rewards: List[float] = []
            update_survival_steps: List[float] = []
            update_forward_distances: List[float] = []
            last_done = 0.0

            for _ in range(rollout_steps):
                obs_tensor = torch.as_tensor(current_observation, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action_tensor, log_prob_tensor, value_tensor = policy.act(obs_tensor)

                action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
                next_observation, reward, done, info = env.step(action)

                buffer.add(
                    observation=current_observation,
                    action=action,
                    log_prob=float(log_prob_tensor.item()),
                    reward=float(reward),
                    done=float(done),
                    value=float(value_tensor.item()),
                )

                global_step += 1
                current_episode_reward += float(reward)
                current_episode_steps += 1
                current_episode_forward_distance = float(info.get("base_x", current_episode_initial_x)) - float(
                    current_episode_initial_x
                )

                if done:
                    update_episode_rewards.append(current_episode_reward)
                    update_survival_steps.append(float(current_episode_steps))
                    update_forward_distances.append(current_episode_forward_distance)

                    recent_episode_rewards.append(current_episode_reward)
                    recent_survival_steps.append(float(current_episode_steps))
                    recent_forward_distances.append(current_episode_forward_distance)

                    next_observation, _ = env.reset()
                    current_episode_reward = 0.0
                    current_episode_steps = 0
                    current_episode_initial_x = float(env.base_x_origin)
                    current_episode_forward_distance = 0.0
                    last_done = 1.0
                else:
                    last_done = 0.0

                current_observation = np.asarray(next_observation, dtype=np.float32)

            with torch.no_grad():
                last_value = float(
                    policy.get_value(
                        torch.as_tensor(current_observation, dtype=torch.float32, device=device).unsqueeze(0)
                    ).item()
                )

            buffer.compute_returns_and_advantages(
                last_value=last_value,
                last_done=last_done,
                gamma=ppo_hparams.gamma,
                gae_lambda=ppo_hparams.gae_lambda,
            )

            for _ in range(ppo_hparams.update_epochs):
                for batch in buffer.iter_minibatches(ppo_hparams.batch_size):
                    advantages = batch["advantages"]
                    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

                    new_log_probs, entropy, values = policy.evaluate_actions(
                        observations=batch["observations"],
                        actions=batch["actions"],
                    )

                    log_ratio = new_log_probs - batch["old_log_probs"]
                    ratio = torch.exp(log_ratio)

                    surrogate_1 = ratio * advantages
                    surrogate_2 = torch.clamp(
                        ratio,
                        1.0 - ppo_hparams.clip_range,
                        1.0 + ppo_hparams.clip_range,
                    ) * advantages

                    policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                    value_loss = F.mse_loss(values, batch["returns"])
                    entropy_bonus = entropy.mean()

                    loss = (
                        policy_loss
                        + ppo_hparams.value_coef * value_loss
                        - ppo_hparams.entropy_coef * entropy_bonus
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), ppo_hparams.max_grad_norm)
                    optimizer.step()

            update_index += 1

            mean_episode_reward = _mean_or_fallback(
                fresh_values=update_episode_rewards,
                recent_values=recent_episode_rewards,
                fallback_value=current_episode_reward,
            )
            mean_survival_steps = _mean_or_fallback(
                fresh_values=update_survival_steps,
                recent_values=recent_survival_steps,
                fallback_value=float(current_episode_steps),
            )
            mean_forward_distance = _mean_or_fallback(
                fresh_values=update_forward_distances,
                recent_values=recent_forward_distances,
                fallback_value=current_episode_forward_distance,
            )

            last_checkpoint_path = save_checkpoint(
                save_path=checkpoint_paths.last_path,
                save_type="last",
                evaluation_summary=latest_evaluation_summary,
                policy=policy,
                optimizer=optimizer,
                residual_cfg=residual_cfg,
                ppo_hparams=ppo_hparams,
                obs_dim=obs_dim,
                action_dim=action_dim,
                global_step=global_step,
                update_index=update_index,
                mean_episode_reward=mean_episode_reward,
                mean_survival_steps=mean_survival_steps,
                mean_forward_distance=mean_forward_distance,
            )

            print(
                f"update={update_index:04d} | "
                f"timesteps={global_step:07d}/{ppo_hparams.total_timesteps:07d} | "
                f"mean_episode_reward={mean_episode_reward:+.4f} | "
                f"mean_survival_steps={mean_survival_steps:.1f} | "
                f"mean_forward_distance={mean_forward_distance:+.4f}"
            )

            if update_index % ppo_hparams.eval_interval_updates == 0:
                latest_deterministic_summary = evaluate_policy_once(
                    policy=policy,
                    residual_config=residual_cfg,
                    max_steps=ppo_hparams.eval_max_steps,
                    deterministic=True,
                    render=False,
                )
                latest_stochastic_summary = evaluate_policy_once(
                    policy=policy,
                    residual_config=residual_cfg,
                    max_steps=ppo_hparams.eval_max_steps,
                    deterministic=False,
                    render=False,
                )
                latest_evaluation_summary = {
                    "update_index": int(update_index),
                    "deterministic": dict(latest_deterministic_summary),
                    "stochastic": dict(latest_stochastic_summary),
                }

                print(
                    f"eval update={update_index:04d} | "
                    f"det_survival={latest_deterministic_summary['survival_steps']} | "
                    f"det_forward={float(latest_deterministic_summary['forward_distance']):+.4f} | "
                    f"det_term={latest_deterministic_summary['terminated_reason']} | "
                    f"sto_survival={latest_stochastic_summary['survival_steps']} | "
                    f"sto_forward={float(latest_stochastic_summary['forward_distance']):+.4f} | "
                    f"sto_term={latest_stochastic_summary['terminated_reason']}"
                )

                refreshed_best_deterministic = is_better_deterministic(
                    latest_deterministic_summary,
                    best_deterministic_summary,
                )
                refreshed_best_stochastic = is_better_stochastic(
                    latest_stochastic_summary,
                    best_stochastic_summary,
                )

                deterministic_save_path = "not_updated"
                stochastic_save_path = "not_updated"

                if refreshed_best_deterministic:
                    best_deterministic_summary = dict(latest_deterministic_summary)
                    save_checkpoint(
                        save_path=checkpoint_paths.best_deterministic_path,
                        save_type="best_deterministic",
                        evaluation_summary=best_deterministic_summary,
                        policy=policy,
                        optimizer=optimizer,
                        residual_cfg=residual_cfg,
                        ppo_hparams=ppo_hparams,
                        obs_dim=obs_dim,
                        action_dim=action_dim,
                        global_step=global_step,
                        update_index=update_index,
                        mean_episode_reward=mean_episode_reward,
                        mean_survival_steps=mean_survival_steps,
                        mean_forward_distance=mean_forward_distance,
                    )
                    deterministic_save_path = str(checkpoint_paths.best_deterministic_path)
                    print(
                        f"saved summary | save_type=best_deterministic | "
                        f"survival_steps={best_deterministic_summary['survival_steps']} | "
                        f"forward_distance={float(best_deterministic_summary['forward_distance']):+.4f} | "
                        f"final_height={float(best_deterministic_summary['final_height']):+.4f} | "
                        f"final_pitch_deg={float(best_deterministic_summary['final_pitch_deg']):+.4f} | "
                        f"final_roll_deg={float(best_deterministic_summary['final_roll_deg']):+.4f}"
                    )

                if refreshed_best_stochastic:
                    best_stochastic_summary = dict(latest_stochastic_summary)
                    save_checkpoint(
                        save_path=checkpoint_paths.best_stochastic_path,
                        save_type="best_stochastic",
                        evaluation_summary=best_stochastic_summary,
                        policy=policy,
                        optimizer=optimizer,
                        residual_cfg=residual_cfg,
                        ppo_hparams=ppo_hparams,
                        obs_dim=obs_dim,
                        action_dim=action_dim,
                        global_step=global_step,
                        update_index=update_index,
                        mean_episode_reward=mean_episode_reward,
                        mean_survival_steps=mean_survival_steps,
                        mean_forward_distance=mean_forward_distance,
                    )
                    stochastic_save_path = str(checkpoint_paths.best_stochastic_path)
                    print(
                        f"saved summary | save_type=best_stochastic | "
                        f"survival_steps={best_stochastic_summary['survival_steps']} | "
                        f"forward_distance={float(best_stochastic_summary['forward_distance']):+.4f} | "
                        f"final_height={float(best_stochastic_summary['final_height']):+.4f} | "
                        f"final_pitch_deg={float(best_stochastic_summary['final_pitch_deg']):+.4f} | "
                        f"final_roll_deg={float(best_stochastic_summary['final_roll_deg']):+.4f}"
                    )

                print(
                    f"best update={update_index:04d} | "
                    f"refresh_best_deterministic={refreshed_best_deterministic} | "
                    f"best_deterministic_path={deterministic_save_path} | "
                    f"refresh_best_stochastic={refreshed_best_stochastic} | "
                    f"best_stochastic_path={stochastic_save_path}"
                )

                # 评估完成后，用最新评估结果刷新一次 last checkpoint，
                # 便于后续 best checkpoint 逻辑直接复用同一份 metadata。
                last_checkpoint_path = save_checkpoint(
                    save_path=checkpoint_paths.last_path,
                    save_type="last",
                    evaluation_summary=latest_evaluation_summary,
                    policy=policy,
                    optimizer=optimizer,
                    residual_cfg=residual_cfg,
                    ppo_hparams=ppo_hparams,
                    obs_dim=obs_dim,
                    action_dim=action_dim,
                    global_step=global_step,
                    update_index=update_index,
                    mean_episode_reward=mean_episode_reward,
                    mean_survival_steps=mean_survival_steps,
                    mean_forward_distance=mean_forward_distance,
                )

        print(f"训练完成，last checkpoint 已保存到: {last_checkpoint_path}")
        return last_checkpoint_path
    except KeyboardInterrupt:
        last_checkpoint_path = save_checkpoint(
            save_path=checkpoint_paths.last_path,
            save_type="last",
            evaluation_summary=latest_evaluation_summary,
            policy=policy,
            optimizer=optimizer,
            residual_cfg=residual_cfg,
            ppo_hparams=ppo_hparams,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_step=global_step,
            update_index=update_index,
            mean_episode_reward=_mean_or_fallback([], recent_episode_rewards, current_episode_reward),
            mean_survival_steps=_mean_or_fallback([], recent_survival_steps, float(current_episode_steps)),
            mean_forward_distance=_mean_or_fallback([], recent_forward_distances, current_episode_forward_distance),
        )
        print(f"训练被中断，已保存当前 last checkpoint: {last_checkpoint_path}")
        return last_checkpoint_path
    finally:
        env.close()


def save_checkpoint(
    save_path: Path,
    save_type: str,
    evaluation_summary: Optional[Dict[str, Any]],
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    residual_cfg: ResidualConfig,
    ppo_hparams: PPOHyperParams,
    obs_dim: int,
    action_dim: int,
    global_step: int,
    update_index: int,
    mean_episode_reward: float,
    mean_survival_steps: float,
    mean_forward_distance: float,
) -> Path:
    """保存训练状态。

    当前支持三类保存类型：
    - `last`
    - `best_deterministic`
    - `best_stochastic`
    """

    allowed_save_types = {"last", "best_deterministic", "best_stochastic"}
    if save_type not in allowed_save_types:
        raise ValueError(f"不支持的 save_type: {save_type}")

    checkpoint = {
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_config": {
            "residual_config": asdict(residual_cfg),
            "ppo_hyperparams": asdict(ppo_hparams),
            "obs_dim": int(obs_dim),
            "action_dim": int(action_dim),
            "global_step": int(global_step),
            "update_index": int(update_index),
            "mean_episode_reward": float(mean_episode_reward),
            "mean_survival_steps": float(mean_survival_steps),
            "mean_forward_distance": float(mean_forward_distance),
            "device": "cpu",
            "algorithm": "mpc_guided_residual_ppo",
        },
        "save_type": save_type,
        "evaluation_summary": None if evaluation_summary is None else dict(evaluation_summary),
    }
    torch.save(checkpoint, save_path)
    return save_path


def _mean_or_fallback(
    fresh_values: List[float],
    recent_values: Deque[float],
    fallback_value: float,
) -> float:
    """优先输出本轮 rollout 的均值；若本轮无完整 episode，则退回最近统计。"""

    if fresh_values:
        return float(np.mean(fresh_values))
    if recent_values:
        return float(np.mean(list(recent_values)))
    return float(fallback_value)


def _parse_args() -> argparse.Namespace:
    """构建命令行参数。"""

    parser = argparse.ArgumentParser(description="训练一个最小可运行的 MPC-guided residual PPO 策略。")
    parser.add_argument("--total-timesteps", type=int, default=None, help="训练总步数。")
    parser.add_argument(
        "--save-path",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/residual_ppo.pt",
        help="基础 checkpoint 保存路径；脚本会自动拆出 last / best_deterministic / best_stochastic 三类文件。",
    )
    parser.add_argument("--resume-from", type=str, default=None, help="从已有 checkpoint 恢复继续训练。")
    parser.add_argument("--render", action="store_true", help="训练时打开 PyBullet GUI。")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_residual_ppo(
        total_timesteps=args.total_timesteps,
        save_path=args.save_path,
        resume_from=args.resume_from,
        render=args.render,
    )
