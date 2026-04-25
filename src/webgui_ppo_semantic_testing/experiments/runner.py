"""End-to-end experiment runner for target, variant, and seed matrices."""

from __future__ import annotations

import json
import random
from pathlib import Path
from time import perf_counter

from webgui_ppo_semantic_testing.config import load_run_config, load_target_config
from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionSource,
    EvaluationRequest,
    ExperimentPlan,
    ExperimentPlanResult,
    ExperimentRunResult,
    ExperimentVariantSpec,
    ExperimentWarmupMode,
    RunCreate,
    RunStatus,
    RunVariant,
    TargetCreate,
    utc_now,
)
from webgui_ppo_semantic_testing.core import BrowserSessionError
from webgui_ppo_semantic_testing.env import GUIEnv, GUIEnvConfig, UIActionType
from webgui_ppo_semantic_testing.evaluation import EvaluationService, write_report_bundle
from webgui_ppo_semantic_testing.extractors import DOMExtractionError
from webgui_ppo_semantic_testing.semantics import (
    SemanticAssistant,
    SemanticPlanningError,
    StagnationDetector,
    StagnationDetectorConfig,
)
from webgui_ppo_semantic_testing.storage import ArtifactStore, Database, RunDataStore, RunRepository, TargetRepository
from webgui_ppo_semantic_testing.telemetry import RunLogger


class ExperimentRunnerError(RuntimeError):
    """Raised when an experiment plan cannot be executed safely."""


class ExperimentRunner:
    """Run research experiment plans and produce comparable evaluation artifacts."""

    def __init__(
        self,
        *,
        database_path: str | Path = "artifacts/system.db",
        artifacts_root: str | Path = "artifacts",
    ):
        self.database = Database(database_path)
        self.database.initialize()
        self.artifacts_root = Path(artifacts_root)
        self.target_repository = TargetRepository(self.database)
        self.run_repository = RunRepository(self.database, artifacts_root=self.artifacts_root)
        self.run_data_store = RunDataStore(self.database)

    def run_plan(self, plan: ExperimentPlan, *, base_dir: str | Path | None = None) -> ExperimentPlanResult:
        """Execute an experiment plan sequentially and write a plan-level result."""

        resolved_base_dir = Path(base_dir or ".")
        result = ExperimentPlanResult(
            plan_name=plan.name,
            metadata={
                "plan_metadata": plan.metadata,
                "database_path": str(self.database.path),
                "artifacts_root": str(self.artifacts_root),
            },
        )

        for target_spec in plan.targets:
            target_path = self._resolve_path(target_spec.target_config_path, resolved_base_dir)
            target = load_target_config(target_path)
            self.target_repository.save(target)

            if plan.warmup.enabled:
                self._warmup_target(target, plan=plan)

            target_run_ids: list[str] = []
            for variant_spec in target_spec.variants:
                run_config_path = self._resolve_path(variant_spec.run_config_path, resolved_base_dir)
                for seed in plan.execution.seeds:
                    run_request = self._build_run_request(
                        target=target,
                        run_config_path=run_config_path,
                        variant_spec=variant_spec,
                        seed=seed,
                    )
                    run_result = self._run_rollout(
                        target=target,
                        run_request=run_request,
                        variant_spec=variant_spec,
                        default_steps=plan.execution.default_rollout_steps,
                    )
                    result.run_results.append(run_result)
                    target_run_ids.append(run_result.run_id)

            if plan.execution.evaluate_after_run and target_run_ids:
                output_dir = (
                    self.artifacts_root
                    / "evaluations"
                    / plan.name
                    / target.id
                    / plan.execution.evaluation_output_subdir
                )
                report = EvaluationService(self.database).build_report(
                    EvaluationRequest(
                        run_ids=target_run_ids,
                        baseline_variant=RunVariant.PPO,
                        proposal_variant=RunVariant.PPO_SEMANTIC,
                    )
                )
                output_paths = write_report_bundle(report, output_dir)
                result.evaluation_output_dirs.append(str(output_dir))
                self._attach_evaluation_path(result, target_run_ids, output_paths.get("json_path"))

        result.completed_at = utc_now()
        self._write_result(plan.name, result)
        return result

    def _resolve_path(self, raw_path: str, base_dir: Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (base_dir / path).resolve()

    def _build_run_request(
        self,
        *,
        target: TargetCreate,
        run_config_path: Path,
        variant_spec: ExperimentVariantSpec,
        seed: int,
    ) -> RunCreate:
        run_request = load_run_config(run_config_path)
        if run_request.target_id != target.id:
            raise ExperimentRunnerError(
                f"run config target_id '{run_request.target_id}' does not match target config id '{target.id}'"
            )

        metadata = {
            **run_request.metadata,
            "experiment_variant": variant_spec.variant.value,
            "experiment_seed": seed,
            "run_config_path": str(run_config_path),
        }
        return run_request.model_copy(
            update={
                "variant": variant_spec.variant,
                "seed": seed,
                "metadata": metadata,
            }
        )

    def _warmup_target(self, target: TargetCreate, *, plan: ExperimentPlan) -> None:
        if plan.warmup.mode == ExperimentWarmupMode.BROWSER:
            steps = 0
        else:
            steps = plan.warmup.steps

        env = GUIEnv(
            target,
            config=GUIEnvConfig(
                max_episode_steps=max(steps, 1),
                browser=target.browser.value,
                headless=target.headless,
            ),
        )
        try:
            observation, _ = env.reset(seed=plan.execution.seeds[0])
            for _ in range(steps):
                action_map = env.current_action_map()
                action_index = self._select_action_index(
                    action_map,
                    variant=RunVariant.RANDOM,
                    rng=random.Random(plan.execution.seeds[0]),
                )
                observation, _, terminated, truncated, _ = env.step(action_index)
                if terminated or truncated:
                    break
        finally:
            env.close()

    def _run_rollout(
        self,
        *,
        target: TargetCreate,
        run_request: RunCreate,
        variant_spec: ExperimentVariantSpec,
        default_steps: int,
    ) -> ExperimentRunResult:
        run = self.run_repository.create(run_request)
        artifact_store = ArtifactStore(run.artifacts_dir)
        run_logger = RunLogger(run, artifact_store=artifact_store, data_store=self.run_data_store)
        env = GUIEnv(
            target,
            config=GUIEnvConfig(
                max_episode_steps=run_request.budget.max_steps,
                browser=run_request.browser.value,
                headless=run_request.headless,
            ),
        )
        detector = StagnationDetector(
            StagnationDetectorConfig(
                window_size=20,
                no_new_state_steps=12,
                no_new_element_steps=20,
                repeated_ratio_threshold=0.70,
                failed_action_ratio_threshold=0.40,
                same_page_ratio_threshold=0.70,
                minimum_history=5,
            )
        )
        assistant = SemanticAssistant(run_request.semantic_config)
        rng = random.Random(run_request.seed)
        max_steps = min(variant_spec.rollout_steps or default_steps, run_request.budget.max_steps)
        semantic_recoveries = 0
        final_status = RunStatus.RUNNING

        try:
            try:
                observation, info = env.reset(seed=run.seed)
                run_logger.record_initial_state(
                    episode_no=info["episode_no"],
                    snapshot=env.current_snapshot(),
                    observation=observation,
                    info=info,
                    driver=env.current_driver(),
                )
                last_nonempty_candidates = env.current_candidates(top_n=25)
                last_candidate_url = env.current_page_summary().url

                for _ in range(max_steps):
                    action_map = env.current_action_map()
                    action_index = self._select_action_index(action_map, variant=run.variant, rng=rng)
                    observation, reward, terminated, truncated, step_info = env.step(action_index)
                    snapshot = env.current_snapshot()
                    run_logger.record_step(
                        episode_no=step_info["episode_no"],
                        step_no=step_info["step_no"],
                        snapshot=snapshot,
                        observation=observation,
                        info=step_info,
                        reward=reward,
                        action_source=self._action_source(run.variant),
                        driver=env.current_driver(),
                    )

                    detector_state = detector.update_from_step(step_info, reward=reward)
                    current_candidates = env.current_candidates(top_n=25)
                    if current_candidates:
                        last_nonempty_candidates = current_candidates
                        last_candidate_url = env.current_page_summary().url

                    if self._should_use_semantics(run_request, detector_state):
                        run_logger.record_stagnation(
                            episode_no=step_info["episode_no"],
                            state=detector_state,
                        )
                        request_page_summary = env.current_page_summary()
                        request_candidates = current_candidates or last_nonempty_candidates
                        if (
                            not request_page_summary.actionable_elements
                            and request_candidates
                            and request_page_summary.url == last_candidate_url
                        ):
                            request_page_summary = request_page_summary.model_copy(
                                update={"actionable_elements": request_candidates}
                            )

                        semantic_started = perf_counter()
                        semantic_request = assistant.build_request(
                            page_summary=request_page_summary,
                            candidates=request_candidates,
                            stagnation_reason=list(detector_state.reason_codes),
                        )
                        semantic_plan = assistant.plan_request(semantic_request)
                        semantic_latency_ms = int((perf_counter() - semantic_started) * 1000)
                        run_logger.record_semantic_call(
                            episode_no=step_info["episode_no"],
                            step_no=step_info["step_no"],
                            provider=run_request.semantic_config.provider.value,
                            model_name=run_request.semantic_config.model_name,
                            request_payload=semantic_request.model_dump(mode="json"),
                            response_payload=semantic_plan.model_dump(mode="json"),
                            parsed_ok=True,
                            latency_ms=semantic_latency_ms,
                        )

                        if semantic_plan.should_override_ppo:
                            try:
                                semantic_action_index = env.map_semantic_plan_to_action(semantic_plan)
                            except RuntimeError:
                                semantic_action_index = None
                            if semantic_action_index is not None:
                                observation, reward, terminated, truncated, step_info = env.step(semantic_action_index)
                                semantic_recoveries += 1
                                run_logger.record_step(
                                    episode_no=step_info["episode_no"],
                                    step_no=step_info["step_no"],
                                    snapshot=env.current_snapshot(),
                                    observation=observation,
                                    info=step_info,
                                    reward=reward,
                                    action_source=ActionSource.SEMANTIC,
                                    driver=env.current_driver(),
                                )
                        break

                    if terminated or truncated:
                        break

                final_status = RunStatus.COMPLETED
                run = self.run_repository.update_status(run.run_id, final_status)
            except (BrowserSessionError, DOMExtractionError, SemanticPlanningError, ValueError) as exc:
                final_status = RunStatus.FAILED
                run = self.run_repository.update_status(run.run_id, final_status)
                self._record_rollout_failure(env=env, run_logger=run_logger, artifact_store=artifact_store, exc=exc)
                raise ExperimentRunnerError(str(exc)) from exc
        finally:
            summary, _ = run_logger.finalize(
                status=final_status,
                ended_at=run.ended_at if run.ended_at else utc_now(),
                metadata={
                    "semantic_recoveries": semantic_recoveries,
                    "rollout_steps_requested": max_steps,
                    "experiment_variant": run.variant.value,
                },
            )
            env.close()

        return ExperimentRunResult(
            run_id=run.run_id,
            target_id=run.target_id,
            variant=run.variant,
            seed=run.seed,
            status=run.status,
            artifacts_dir=run.artifacts_dir,
            summary_path=str(artifact_store.summary_path),
            checkpoint_path=None,
        )

    def _select_action_index(self, action_map: object, *, variant: RunVariant, rng: random.Random) -> int:
        actions = list(getattr(action_map, "actions", []))
        valid_actions = [
            action
            for action in actions
            if getattr(action, "valid", False) and getattr(action, "action_type", None) != UIActionType.NOOP
        ]
        if not valid_actions:
            if not actions:
                raise ExperimentRunnerError("action map does not contain any actions")
            return int(getattr(actions[-1], "index"))
        if variant == RunVariant.RANDOM:
            return int(getattr(rng.choice(valid_actions), "index"))
        return int(getattr(valid_actions[0], "index"))

    def _action_source(self, variant: RunVariant) -> ActionSource:
        if variant == RunVariant.PPO:
            return ActionSource.PPO
        if variant == RunVariant.PPO_SEMANTIC:
            return ActionSource.PPO
        return ActionSource.FALLBACK

    def _should_use_semantics(self, run_request: RunCreate, detector_state: object) -> bool:
        return (
            run_request.variant == RunVariant.PPO_SEMANTIC
            and run_request.semantic_config.enabled
            and bool(getattr(detector_state, "is_stagnant", False))
        )

    def _record_rollout_failure(
        self,
        *,
        env: GUIEnv,
        run_logger: RunLogger,
        artifact_store: ArtifactStore,
        exc: Exception,
    ) -> None:
        try:
            snapshot = env.current_snapshot()
        except Exception:
            return
        try:
            driver = env.current_driver()
        except Exception:
            driver = None
        screenshot_path = artifact_store.capture_screenshot(driver, episode_no=1, step_no=9999)
        dom_path = artifact_store.write_dom_dump(
            episode_no=1,
            step_no=9999,
            html=str(getattr(driver, "page_source", "") or ""),
        )
        run_logger.record_failure(
            episode_no=1,
            step_no=9999,
            fingerprint=snapshot.fingerprint,
            page_url=snapshot.url,
            failure_class=exc.__class__.__name__,
            message=str(exc),
            screenshot_path=screenshot_path,
            dom_path=dom_path,
        )

    def _attach_evaluation_path(
        self,
        result: ExperimentPlanResult,
        target_run_ids: list[str],
        evaluation_json_path: str | None,
    ) -> None:
        if evaluation_json_path is None:
            return
        target_run_id_set = set(target_run_ids)
        for run_result in result.run_results:
            if run_result.run_id in target_run_id_set:
                run_result.evaluation_json_path = evaluation_json_path

    def _write_result(self, plan_name: str, result: ExperimentPlanResult) -> str:
        root = self.artifacts_root / "experiments" / plan_name
        root.mkdir(parents=True, exist_ok=True)
        path = root / "experiment_result.json"
        path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return str(path)
