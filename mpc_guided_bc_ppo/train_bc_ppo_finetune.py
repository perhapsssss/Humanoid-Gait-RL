"""BC warm start + PPO fine-tune 训练入口。

设计目标：
1. 复用现有 `train_residual_ppo.py` 的 PPO 骨架；
2. 不改 `residual_env.py`；
3. 不重写 PPO；
4. 仅在 PPO actor 初始化阶段接入 BC 权重；
5. 当前只针对平地场景，不引入坡地和地形与扰动验证地形。
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mpc_guided_bc_ppo.residual_config import ResidualConfig, create_default_residual_config
    from mpc_guided_bc_ppo.residual_env import ResidualMPCEnv
    from mpc_guided_bc_ppo.train_residual_ppo import (
        ActorCritic,
        PPOHyperParams,
        RolloutBuffer,
        build_checkpoint_paths,
        build_conservative_hyperparams,
        evaluate_policy_once,
        is_better_deterministic,
        is_better_stochastic,
    )
except ImportError:
    from residual_config import ResidualConfig, create_default_residual_config
    from residual_env import ResidualMPCEnv
    from train_residual_ppo import (
        ActorCritic,
        PPOHyperParams,
        RolloutBuffer,
        build_checkpoint_paths,
        build_conservative_hyperparams,
        evaluate_policy_once,
        is_better_deterministic,
        is_better_stochastic,
    )


def train_bc_ppo_finetune(
    bc_checkpoint: str | Path,
    total_timesteps: Optional[int] = None,
    save_path: str | Path = "mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune.pt",
    resume_from: Optional[str | Path] = None,
    render: bool = False,
) -> Path:
    """使用 BC 初始化的 actor backbone 做 PPO 微调。"""

    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)

    device = torch.device("cpu")
    residual_cfg = create_default_residual_config()
    residual_cfg.observation.use_terrain_slope = False
    _apply_bc_finetune_overrides(residual_cfg)
    ppo_hparams = build_bc_finetune_hyperparams(residual_cfg, total_timesteps=total_timesteps)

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

    bc_init_summary: Optional[Dict[str, Any]] = None
    global_step = 0
    update_index = 0
    latest_deterministic_summary: Optional[Dict[str, Any]] = None
    latest_stochastic_summary: Optional[Dict[str, Any]] = None
    latest_evaluation_summary: Optional[Dict[str, Any]] = None
    best_deterministic_summary: Optional[Dict[str, float | str]] = None
    best_stochastic_summary: Optional[Dict[str, float | str]] = None

    current_observation = np.asarray(observation, dtype=np.float32)
    current_episode_reward = 0.0
    current_episode_steps = 0
    current_episode_initial_x = float(env.base_x_origin)
    current_episode_forward_distance = 0.0

    recent_episode_rewards: Deque[float] = deque(maxlen=10)
    recent_survival_steps: Deque[float] = deque(maxlen=10)
    recent_forward_distances: Deque[float] = deque(maxlen=10)

    if resume_from is not None:
        resume_path = _resolve_path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"未找到 PPO resume checkpoint: {resume_path}")

        resume_checkpoint = torch.load(resume_path, map_location=device)
        policy.load_state_dict(resume_checkpoint["model_state_dict"])

        optimizer_state = resume_checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)

        training_config = resume_checkpoint.get("training_config", {})
        global_step = int(training_config.get("global_step", 0))
        update_index = int(training_config.get("update_index", 0))
        bc_init_summary = training_config.get("bc_initialization")

        resume_evaluation_summary = resume_checkpoint.get("evaluation_summary")
        if isinstance(resume_evaluation_summary, dict):
            latest_evaluation_summary = dict(resume_evaluation_summary)
            deterministic_block = resume_evaluation_summary.get("deterministic")
            stochastic_block = resume_evaluation_summary.get("stochastic")
            if isinstance(deterministic_block, dict):
                latest_deterministic_summary = dict(deterministic_block)
            if isinstance(stochastic_block, dict):
                latest_stochastic_summary = dict(stochastic_block)

        if checkpoint_paths.best_deterministic_path.exists():
            best_det_checkpoint = torch.load(checkpoint_paths.best_deterministic_path, map_location=device)
            best_det_summary = best_det_checkpoint.get("evaluation_summary")
            if isinstance(best_det_summary, dict):
                best_deterministic_summary = dict(best_det_summary)

        if checkpoint_paths.best_stochastic_path.exists():
            best_sto_checkpoint = torch.load(checkpoint_paths.best_stochastic_path, map_location=device)
            best_sto_summary = best_sto_checkpoint.get("evaluation_summary")
            if isinstance(best_sto_summary, dict):
                best_stochastic_summary = dict(best_sto_summary)

        print(
            f"resume finetune=True | "
            f"resume_global_step={global_step} | "
            f"resume_update_index={update_index} | "
            f"resume_checkpoint={resume_path}"
        )
    else:
        bc_init_summary = initialize_actor_backbone_from_bc_checkpoint(
            policy=policy,
            bc_checkpoint_path=bc_checkpoint,
            device=device,
        )
        _set_module_trainable(policy.actor_body, trainable=False)
        bc_init_summary["actor_backbone_frozen_updates"] = int(1)
        print(
            f"resume finetune=False | "
            f"bc_backbone_initialized=True | "
            f"bc_checkpoint={bc_init_summary['resolved_path']} | "
            f"matched_tensors={bc_init_summary['matched_tensor_count']}"
        )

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
            if bc_init_summary is not None and update_index == int(bc_init_summary.get("actor_backbone_frozen_updates", 0)):
                _set_module_trainable(policy.actor_body, trainable=True)
                print(
                    f"update={update_index:04d} | "
                    f"actor_backbone_unfrozen=True"
                )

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

            last_checkpoint_path = save_bc_ppo_checkpoint(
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
                bc_initialization=bc_init_summary,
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
                    save_bc_ppo_checkpoint(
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
                        bc_initialization=bc_init_summary,
                    )
                    deterministic_save_path = str(checkpoint_paths.best_deterministic_path)

                if refreshed_best_stochastic:
                    best_stochastic_summary = dict(latest_stochastic_summary)
                    save_bc_ppo_checkpoint(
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
                        bc_initialization=bc_init_summary,
                    )
                    stochastic_save_path = str(checkpoint_paths.best_stochastic_path)

                print(
                    f"best update={update_index:04d} | "
                    f"refresh_best_deterministic={refreshed_best_deterministic} | "
                    f"best_deterministic_path={deterministic_save_path} | "
                    f"refresh_best_stochastic={refreshed_best_stochastic} | "
                    f"best_stochastic_path={stochastic_save_path}"
                )

                last_checkpoint_path = save_bc_ppo_checkpoint(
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
                    bc_initialization=bc_init_summary,
                )

        print(f"BC->PPO 微调完成，last checkpoint 已保存到: {last_checkpoint_path}")
        return last_checkpoint_path
    except KeyboardInterrupt:
        last_checkpoint_path = save_bc_ppo_checkpoint(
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
            bc_initialization=bc_init_summary,
        )
        print(f"训练被中断，已保存当前 last checkpoint: {last_checkpoint_path}")
        return last_checkpoint_path
    finally:
        env.close()


def initialize_actor_backbone_from_bc_checkpoint(
    policy: ActorCritic,
    bc_checkpoint_path: str | Path,
    device: torch.device,
) -> Dict[str, Any]:
    """从 BC checkpoint 中提取并加载 actor backbone 权重。"""

    resolved_path = _resolve_path(bc_checkpoint_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"未找到 BC checkpoint: {resolved_path}")

    checkpoint = torch.load(resolved_path, map_location=device)
    source_state_dict = _extract_state_dict(checkpoint)
    actor_backbone_state = policy.actor_body.state_dict()

    updated_state = dict(actor_backbone_state)
    matched_key_pairs: Dict[str, str] = {}
    used_source_keys: set[str] = set()

    for target_key, target_tensor in actor_backbone_state.items():
        source_key = _find_matching_source_key(
            target_key=target_key,
            target_tensor=target_tensor,
            source_state_dict=source_state_dict,
            used_source_keys=used_source_keys,
        )
        if source_key is None:
            continue
        updated_state[target_key] = source_state_dict[source_key].detach().to(device="cpu", dtype=target_tensor.dtype)
        matched_key_pairs[target_key] = source_key
        used_source_keys.add(source_key)

    if not matched_key_pairs:
        raise RuntimeError(
            "未能从 BC checkpoint 中匹配到任何 actor backbone 权重。"
            "请确认 BC 模型包含与 PPO actor backbone 兼容的隐藏层。"
        )

    policy.actor_body.load_state_dict(updated_state)
    return {
        "resolved_path": str(resolved_path),
        "matched_tensor_count": int(len(matched_key_pairs)),
        "matched_key_pairs": dict(matched_key_pairs),
        "checkpoint_keys": tuple(sorted(checkpoint.keys())) if isinstance(checkpoint, dict) else (),
        "source_algorithm": _extract_algorithm_name(checkpoint),
        "backbone_init_only": True,
        "actor_output_initialized_from_bc": False,
    }


def save_bc_ppo_checkpoint(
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
    bc_initialization: Optional[Dict[str, Any]],
) -> Path:
    """保存 BC 初始化后的 PPO 微调 checkpoint。"""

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
            "algorithm": "mpc_guided_bc_ppo_finetune",
            "bc_initialization": None if bc_initialization is None else dict(bc_initialization),
            "stage": "flat_ground_bc_warm_start_ppo_finetune",
        },
        "save_type": save_type,
        "evaluation_summary": None if evaluation_summary is None else dict(evaluation_summary),
    }
    torch.save(checkpoint, save_path)
    return save_path


def build_bc_finetune_hyperparams(
    residual_cfg: ResidualConfig,
    total_timesteps: Optional[int] = None,
) -> PPOHyperParams:
    """为 BC warm start 单独导出一套更适合微调的 PPO 超参数。"""

    base_hparams = build_conservative_hyperparams(
        residual_cfg=residual_cfg,
        total_timesteps=total_timesteps,
    )

    return PPOHyperParams(
        total_timesteps=base_hparams.total_timesteps,
        rollout_steps=max(128, min(512, base_hparams.total_timesteps)),
        update_epochs=6,
        batch_size=max(64, min(256, base_hparams.rollout_steps)),
        learning_rate=min(float(residual_cfg.training.learning_rate), 2.0e-4),
        gamma=base_hparams.gamma,
        gae_lambda=base_hparams.gae_lambda,
        clip_range=base_hparams.clip_range,
        entropy_coef=min(float(residual_cfg.training.entropy_coef), 5.0e-4),
        value_coef=base_hparams.value_coef,
        max_grad_norm=base_hparams.max_grad_norm,
        eval_interval_updates=2,
        eval_max_steps=base_hparams.eval_max_steps,
    )


def _apply_bc_finetune_overrides(residual_cfg: ResidualConfig) -> None:
    """只对 BC->PPO 新线生效的环境与奖励微调。"""

    residual_cfg.action.action_smoothing_alpha = 0.28
    residual_cfg.reward.action_penalty_weight = 0.015
    residual_cfg.reward.action_smoothness_weight = 0.012


def _set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = bool(trainable)


def _extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in (
            "model_state_dict",
            "state_dict",
            "policy_state_dict",
            "bc_model_state_dict",
            "student_state_dict",
        ):
            candidate = checkpoint.get(key)
            if _looks_like_state_dict(candidate):
                return candidate
        if _looks_like_state_dict(checkpoint):
            return checkpoint
    raise KeyError("无法从 BC checkpoint 中解析出 state_dict。")


def _looks_like_state_dict(candidate: Any) -> bool:
    if not isinstance(candidate, Mapping) or not candidate:
        return False
    return all(isinstance(key, str) and torch.is_tensor(value) for key, value in candidate.items())


def _find_matching_source_key(
    target_key: str,
    target_tensor: torch.Tensor,
    source_state_dict: Mapping[str, torch.Tensor],
    used_source_keys: set[str],
) -> Optional[str]:
    candidate_keys = [
        f"actor_body.{target_key}",
        f"backbone.{target_key}",
        f"policy_backbone.{target_key}",
        f"feature_extractor.{target_key}",
        f"encoder.{target_key}",
        f"mlp.{target_key}",
        f"network.{target_key}",
        target_key,
    ]
    for candidate_key in candidate_keys:
        source_tensor = source_state_dict.get(candidate_key)
        if (
            source_tensor is not None
            and source_tensor.shape == target_tensor.shape
            and candidate_key not in used_source_keys
        ):
            return candidate_key

    suffix_matches = [
        source_key
        for source_key, source_tensor in source_state_dict.items()
        if source_key.endswith(target_key)
        and source_tensor.shape == target_tensor.shape
        and source_key not in used_source_keys
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def _extract_algorithm_name(checkpoint: Any) -> Optional[str]:
    if not isinstance(checkpoint, Mapping):
        return None
    training_config = checkpoint.get("training_config")
    if isinstance(training_config, Mapping):
        algorithm = training_config.get("algorithm")
        if algorithm is not None:
            return str(algorithm)
    algorithm = checkpoint.get("algorithm")
    return None if algorithm is None else str(algorithm)


def _resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _mean_or_fallback(
    fresh_values: List[float],
    recent_values: Deque[float],
    fallback_value: float,
) -> float:
    if fresh_values:
        return float(np.mean(fresh_values))
    if recent_values:
        return float(np.mean(list(recent_values)))
    return float(fallback_value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 BC 初始化做 PPO fine-tune。")
    parser.add_argument("--bc-checkpoint", type=str, required=True, help="BC checkpoint 路径。")
    parser.add_argument("--total-timesteps", type=int, default=None, help="PPO 微调总步数。")
    parser.add_argument(
        "--save-path",
        type=str,
        default="mpc_guided_bc_ppo/checkpoints/bc_ppo_finetune.pt",
        help="基础 checkpoint 保存路径；脚本会自动拆出 last / best_deterministic / best_stochastic 三类文件。",
    )
    parser.add_argument("--resume-from", type=str, default=None, help="从已有 fine-tune checkpoint 恢复训练。")
    parser.add_argument("--render", action="store_true", help="训练时打开 PyBullet GUI。")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_bc_ppo_finetune(
        bc_checkpoint=args.bc_checkpoint,
        total_timesteps=args.total_timesteps,
        save_path=args.save_path,
        resume_from=args.resume_from,
        render=args.render,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "initialize_actor_backbone_from_bc_checkpoint",
    "save_bc_ppo_checkpoint",
    "train_bc_ppo_finetune",
]
