"""Stable-Baselines3 PPO training helpers for the research prototype."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from webgui_ppo_semantic_testing.contracts.schemas import PPOConfig, RunCreate, TargetCreate, utc_now
from webgui_ppo_semantic_testing.env import GUIEnv, GUIEnvConfig

from .policy_wrappers import FlattenedObservationWrapper, flatten_observation

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / "artifacts" / ".mplconfig").resolve()))

try:  # pragma: no cover - import guard exercised in dependency-light environments
    from stable_baselines3 import PPO
except ImportError:  # pragma: no cover - handled at runtime
    PPO = None

try:  # pragma: no cover - import guard exercised in dependency-light environments
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
except ImportError:  # pragma: no cover - handled at runtime
    ActionMasker = None
    MaskablePPO = None


class PPOBackendUnavailableError(RuntimeError):
    """Raised when Stable-Baselines3 or the requested backend is unavailable."""


@dataclass(frozen=True)
class PPOTrainerConfig:
    total_timesteps: int = 2048
    policy: str = "MlpPolicy"
    device: str = "auto"
    verbose: int = 0
    progress_bar: bool = False
    checkpoint_name: str = "ppo_baseline"


@dataclass(frozen=True)
class PPOTrainResult:
    algorithm: str
    checkpoint_path: str
    metadata_path: str
    total_timesteps: int
    used_action_masking: bool
    observation_dim: int
    action_dim: int
    seed: int | None


def _action_mask_for_env(env: gym.Env) -> np.ndarray:
    if hasattr(env, "action_masks"):
        return np.asarray(env.action_masks(), dtype=bool)
    if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "action_masks"):
        return np.asarray(env.unwrapped.action_masks(), dtype=bool)
    raise AttributeError("environment does not expose action_masks()")


class PPOTrainer:
    """Train and serve a PPO baseline over the prototype GUI environment."""

    def __init__(
        self,
        env_factory: Callable[[], gym.Env],
        *,
        ppo_config: PPOConfig | None = None,
        artifacts_dir: str | Path = "artifacts",
        trainer_config: PPOTrainerConfig | None = None,
        seed: int | None = None,
    ):
        self.env_factory = env_factory
        self.ppo_config = ppo_config or PPOConfig()
        self.artifacts_dir = Path(artifacts_dir)
        self.trainer_config = trainer_config or PPOTrainerConfig()
        self.seed = seed

        self._model: Any | None = None
        self._algorithm_name = "ppo"
        self._raw_observation_space: gym.Space | None = None
        self._prepared_observation_space: gym.Space | None = None
        self._action_space: gym.Space | None = None
        self._uses_action_masking = False
        self._training_env: gym.Env | None = None

    @classmethod
    def for_web_target(
        cls,
        target: TargetCreate,
        run_request: RunCreate,
        *,
        artifacts_dir: str | Path,
        trainer_config: PPOTrainerConfig | None = None,
        env_config: GUIEnvConfig | None = None,
    ) -> "PPOTrainer":
        resolved_env_config = env_config or GUIEnvConfig(
            max_episode_steps=run_request.budget.max_steps,
            browser=run_request.browser.value,
            headless=run_request.headless,
        )

        def factory() -> GUIEnv:
            return GUIEnv(target, config=resolved_env_config)

        return cls(
            factory,
            ppo_config=run_request.ppo_config,
            artifacts_dir=artifacts_dir,
            trainer_config=trainer_config,
            seed=run_request.seed,
        )

    @property
    def model(self) -> Any:
        if self._model is None:
            raise RuntimeError("PPO model has not been trained or loaded yet")
        return self._model

    def close(self) -> None:
        if self._training_env is not None:
            self._training_env.close()
            self._training_env = None

    def train(
        self,
        *,
        total_timesteps: int | None = None,
        checkpoint_name: str | None = None,
    ) -> PPOTrainResult:
        effective_total_timesteps = self._resolve_total_timesteps(total_timesteps)
        model = self._build_model()
        model.learn(
            total_timesteps=effective_total_timesteps,
            progress_bar=self.trainer_config.progress_bar,
        )
        result = self.save_checkpoint(
            checkpoint_name=checkpoint_name or self.trainer_config.checkpoint_name,
            total_timesteps=int(model.num_timesteps),
        )
        self.close()
        return result

    def save_checkpoint(
        self,
        *,
        checkpoint_name: str,
        total_timesteps: int | None = None,
    ) -> PPOTrainResult:
        model = self.model
        checkpoints_dir = self.artifacts_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoints_dir / f"{checkpoint_name}.zip"
        metadata_path = checkpoints_dir / f"{checkpoint_name}.json"
        model.save(str(checkpoint_path))

        if self._prepared_observation_space is None or self._action_space is None:
            raise RuntimeError("trainer observation/action spaces are not initialized")

        resolved_total_timesteps = int(total_timesteps if total_timesteps is not None else model.num_timesteps)
        metadata = {
            "algorithm": self._algorithm_name,
            "checkpoint_path": str(checkpoint_path),
            "total_timesteps": resolved_total_timesteps,
            "used_action_masking": self._uses_action_masking,
            "observation_dim": int(np.prod(self._prepared_observation_space.shape)),
            "action_dim": int(self._action_space.n),
            "seed": self.seed,
            "saved_at": utc_now().isoformat(),
            "ppo_config": self.ppo_config.model_dump(mode="json"),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return PPOTrainResult(
            algorithm=self._algorithm_name,
            checkpoint_path=str(checkpoint_path),
            metadata_path=str(metadata_path),
            total_timesteps=resolved_total_timesteps,
            used_action_masking=self._uses_action_masking,
            observation_dim=int(np.prod(self._prepared_observation_space.shape)),
            action_dim=int(self._action_space.n),
            seed=self.seed,
        )

    def load_checkpoint(self, checkpoint_path: str | Path) -> "PPOTrainer":
        resolved_path = Path(checkpoint_path)
        metadata_path = resolved_path.with_suffix(".json")

        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        use_action_masking = self._resolve_action_masking(
            requested=bool(metadata.get("used_action_masking", self.ppo_config.use_action_mask))
        )
        env = self._build_runtime_env(use_action_masking=use_action_masking)
        algorithm_class, algorithm_name = self._select_algorithm_class(use_action_masking=use_action_masking)
        self._model = algorithm_class.load(str(resolved_path), env=env, device=self.trainer_config.device)
        self._training_env = env
        self._algorithm_name = algorithm_name
        self._uses_action_masking = use_action_masking
        return self

    def predict(
        self,
        observation: object,
        *,
        action_mask: np.ndarray | None = None,
        deterministic: bool = True,
    ) -> tuple[int, dict[str, object]]:
        model = self.model
        prepared_observation = self._prepare_observation(observation)
        resolved_action_mask = None if action_mask is None else np.asarray(action_mask, dtype=bool)

        if self._uses_action_masking:
            action, state = model.predict(
                prepared_observation,
                deterministic=deterministic,
                action_masks=resolved_action_mask,
            )
        else:
            action, state = model.predict(prepared_observation, deterministic=deterministic)

        action_value = int(np.asarray(action).reshape(-1)[0])
        return action_value, {
            "used_action_masking": self._uses_action_masking,
            "mask_valid_count": int(resolved_action_mask.sum()) if resolved_action_mask is not None else None,
            "state": state,
        }

    def preview_action(self, *, deterministic: bool = True) -> dict[str, object]:
        env = self._build_runtime_env(use_action_masking=False)
        try:
            observation, info = env.reset(seed=self.seed)
            action_mask = env.action_masks() if hasattr(env, "action_masks") else None
            action, meta = self.predict(
                observation,
                action_mask=action_mask,
                deterministic=deterministic,
            )
            return {
                "url": info.get("url"),
                "fingerprint": info.get("fingerprint"),
                "action": action,
                "valid_action_count": int(np.asarray(action_mask).sum()) if action_mask is not None else env.action_space.n,
                "used_action_masking": meta["used_action_masking"],
            }
        finally:
            env.close()

    def _build_model(self):
        if PPO is None:
            raise PPOBackendUnavailableError("stable-baselines3 is required for PPO training")

        self.close()
        use_action_masking = self._resolve_action_masking(requested=self.ppo_config.use_action_mask)
        env = self._build_runtime_env(use_action_masking=use_action_masking)
        algorithm_class, algorithm_name = self._select_algorithm_class(
            use_action_masking=use_action_masking
        )

        self._model = algorithm_class(
            self.trainer_config.policy,
            env,
            learning_rate=self.ppo_config.learning_rate,
            n_steps=self.ppo_config.n_steps,
            batch_size=self.ppo_config.batch_size,
            n_epochs=self.ppo_config.n_epochs,
            gamma=self.ppo_config.gamma,
            gae_lambda=self.ppo_config.gae_lambda,
            clip_range=self.ppo_config.clip_range,
            vf_coef=self.ppo_config.vf_coef,
            verbose=self.trainer_config.verbose,
            device=self.trainer_config.device,
            seed=self.seed,
        )
        self._algorithm_name = algorithm_name
        self._training_env = env
        self._uses_action_masking = algorithm_name == "maskable_ppo"
        return self._model

    def _build_runtime_env(self, *, use_action_masking: bool) -> gym.Env:
        env = self.env_factory()
        self._raw_observation_space = env.observation_space
        prepared_env = self._prepare_env(env)
        if use_action_masking:
            if MaskablePPO is None or ActionMasker is None:
                raise PPOBackendUnavailableError("sb3-contrib is required for action-masked PPO")
            prepared_env = ActionMasker(prepared_env, _action_mask_for_env)
        self._prepared_observation_space = prepared_env.observation_space
        self._action_space = prepared_env.action_space
        return prepared_env

    def _prepare_env(self, env: gym.Env) -> gym.Env:
        if isinstance(env.observation_space, gym.spaces.Dict):
            return FlattenedObservationWrapper(env)
        return env

    def _prepare_observation(self, observation: object) -> np.ndarray:
        if self._prepared_observation_space is None:
            raise RuntimeError("trainer observation space is not initialized")

        if isinstance(observation, dict):
            if self._raw_observation_space is None:
                raise RuntimeError("trainer raw observation space is not initialized")
            return flatten_observation(self._raw_observation_space, observation)
        return np.asarray(observation, dtype=np.float32)

    def _resolve_total_timesteps(self, total_timesteps: int | None) -> int:
        effective_total_timesteps = total_timesteps or self.trainer_config.total_timesteps
        if effective_total_timesteps < self.ppo_config.n_steps:
            raise ValueError(
                "total_timesteps must be greater than or equal to ppo_config.n_steps "
                f"({self.ppo_config.n_steps})"
            )
        return effective_total_timesteps

    def _select_algorithm_class(self, *, use_action_masking: bool):
        if use_action_masking:
            if MaskablePPO is None:
                raise PPOBackendUnavailableError("sb3-contrib is required for action-masked PPO")
            return MaskablePPO, "maskable_ppo"
        if PPO is None:
            raise PPOBackendUnavailableError("stable-baselines3 is required for PPO training")
        return PPO, "ppo"

    def _resolve_action_masking(self, *, requested: bool) -> bool:
        if not requested:
            return False
        return MaskablePPO is not None and ActionMasker is not None
