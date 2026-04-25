"""CLI entrypoint for local bootstrap and validation tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from webgui_ppo_semantic_testing.api import create_app
from webgui_ppo_semantic_testing.config import (
    export_schemas,
    load_experiment_plan,
    load_run_config,
    load_target_config,
)
from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionSource,
    BrowserName,
    DOMExtractionConfig,
    EvaluationRequest,
    RunStatus,
    RunVariant,
)
from webgui_ppo_semantic_testing.core import BrowserSessionError, WebDriverManager
from webgui_ppo_semantic_testing.env import GUIEnv, GUIEnvConfig, UIActionType
from webgui_ppo_semantic_testing.evaluation import EvaluationService, write_report_bundle
from webgui_ppo_semantic_testing.experiments import ExperimentRunner
from webgui_ppo_semantic_testing.extractors import DOMExtractionError, DOMExtractor
from webgui_ppo_semantic_testing.semantics import (
    SemanticAssistant,
    SemanticPlanningError,
    StagnationDetector,
    StagnationDetectorConfig,
)
from webgui_ppo_semantic_testing.storage import ArtifactStore, CheckpointStore, Database, RunDataStore, RunRepository, TargetRepository
from webgui_ppo_semantic_testing.telemetry import RunLogger, configure_logging

try:
    import typer
except ImportError:  # pragma: no cover - fallback path
    typer = None

DEFAULT_DB_PATH = Path("artifacts/system.db")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")


def _emit(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _select_smoke_action(action_map):
    return next(
        (
            action
            for action in action_map.actions
            if action.valid and action.action_type != UIActionType.NOOP
        ),
        action_map.actions[-1],
    )


def _evaluate_runs(
    *,
    db_path: Path,
    target_id: str | None,
    run_ids: list[str],
    baseline_variant: RunVariant,
    proposal_variant: RunVariant,
    output_dir: Path | None,
) -> None:
    database = Database(db_path)
    database.initialize()
    evaluator = EvaluationService(database)
    report = evaluator.build_report(
        EvaluationRequest(
            run_ids=run_ids,
            target_id=target_id,
            baseline_variant=baseline_variant,
            proposal_variant=proposal_variant,
        )
    )
    output_paths = write_report_bundle(report, output_dir) if output_dir is not None else {}
    _emit(
        {
            "generated_at": report.generated_at,
            "total_runs": report.total_runs,
            "targets": [target.model_dump(mode="json") for target in report.targets],
            "output_paths": output_paths,
        }
    )


def _run_experiment(
    *,
    plan_path: Path,
    db_path: Path,
    artifacts_root: Path,
) -> None:
    plan = load_experiment_plan(plan_path)
    runner = ExperimentRunner(database_path=db_path, artifacts_root=artifacts_root)
    result = runner.run_plan(plan, base_dir=plan_path.parent)
    _emit(result.model_dump(mode="json"))


def _init_db(db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()
    _emit({"status": "ok", "database_path": str(database.path)})


def _register_target(config_path: Path, db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()
    repository = TargetRepository(database)
    target = repository.save(load_target_config(config_path))
    _emit(target.model_dump(mode="json"))


def _list_targets(db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()
    repository = TargetRepository(database)
    _emit([target.model_dump(mode="json") for target in repository.list()])


def _show_schemas(output_path: Path | None) -> None:
    payload = export_schemas(output_path)
    _emit({"schemas": list(payload.keys()), "output_path": str(output_path) if output_path else None})


def _healthcheck(db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()
    _emit(
        {
            "status": "ok",
            "database_path": str(database.path),
            "artifacts_root": str(DEFAULT_ARTIFACTS_ROOT),
        }
    )


def _serve_api(host: str, port: int, db_path: Path, artifacts_root: Path) -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("uvicorn is required to serve the API") from exc

    app = create_app(database_path=db_path, artifacts_root=artifacts_root)
    uvicorn.run(app, host=host, port=port)


def _browser_smoke(
    config_path: Path,
    *,
    browser: BrowserName | None,
    headed: bool,
    explicit_wait_seconds: float,
    page_load_timeout_seconds: int,
    remote_url: str | None,
) -> None:
    target = load_target_config(config_path)
    manager = WebDriverManager()
    session_config = manager.build_session_config(
        target,
        browser=browser,
        headless=False if headed else None,
        explicit_wait_seconds=explicit_wait_seconds,
        page_load_timeout_seconds=page_load_timeout_seconds,
        remote_url=remote_url,
    )
    try:
        with manager.session(session_config) as session:
            _emit(session.metadata.model_dump(mode="json"))
    except BrowserSessionError as exc:
        raise RuntimeError(str(exc)) from exc


def _dom_smoke(
    config_path: Path,
    *,
    browser: BrowserName | None,
    headed: bool,
    explicit_wait_seconds: float,
    page_load_timeout_seconds: int,
    remote_url: str | None,
    max_elements: int,
    include_hidden: bool,
) -> None:
    target = load_target_config(config_path)
    manager = WebDriverManager()
    extractor = DOMExtractor(
        DOMExtractionConfig(
            max_elements=max_elements,
            include_hidden=include_hidden,
        )
    )
    session_config = manager.build_session_config(
        target,
        browser=browser,
        headless=False if headed else None,
        explicit_wait_seconds=explicit_wait_seconds,
        page_load_timeout_seconds=page_load_timeout_seconds,
        remote_url=remote_url,
    )
    try:
        with manager.session(session_config) as session:
            snapshot = extractor.extract(session.driver)
            _emit(snapshot.model_dump(mode="json"))
    except (BrowserSessionError, DOMExtractionError) as exc:
        raise RuntimeError(str(exc)) from exc


def _env_smoke(
    config_path: Path,
    *,
    browser: BrowserName | None,
    headed: bool,
    remote_url: str | None,
    max_episode_steps: int,
    steps: int,
) -> None:
    target = load_target_config(config_path)
    env = GUIEnv(
        target,
        config=GUIEnvConfig(
            max_episode_steps=max_episode_steps,
            browser=browser.value if browser else None,
            headless=False if headed else None,
            remote_url=remote_url,
        ),
    )
    try:
        try:
            observation, info = env.reset()
            step_events: list[dict[str, object]] = []
            for _ in range(steps):
                action_map = env.current_action_map()
                candidate = next(
                    (
                        action
                        for action in action_map.actions
                        if action.valid and action.action_type != UIActionType.NOOP
                    ),
                    action_map.actions[-1],
                )
                observation, reward, terminated, truncated, step_info = env.step(candidate.index)
                step_events.append(
                    {
                        "step_no": step_info["step_no"],
                        "action_type": step_info["action"]["action_type"] if step_info["action"] else None,
                        "element_uid": step_info["action"]["element_uid"] if step_info["action"] else None,
                        "reward": reward,
                        "new_state": step_info["new_state"],
                        "action_success": step_info["action_success"],
                        "fingerprint": step_info["fingerprint"],
                    }
                )
                if terminated or truncated:
                    break

            _emit(
                {
                    "initial_url": info["url"],
                    "initial_fingerprint": info["fingerprint"],
                    "observation_shapes": {
                        "global_features": list(observation["global_features"].shape),
                        "element_features": list(observation["element_features"].shape),
                    },
                    "valid_action_count": info["valid_action_count"],
                    "steps": step_events,
                }
            )
        except (BrowserSessionError, DOMExtractionError) as exc:
            raise RuntimeError(str(exc)) from exc
    finally:
        env.close()


def _ppo_smoke(
    target_config_path: Path,
    run_config_path: Path,
    *,
    db_path: Path,
    artifacts_root: Path,
    total_timesteps: int,
    checkpoint_name: str,
) -> None:
    from webgui_ppo_semantic_testing.agents import PPOBackendUnavailableError, PPOTrainer, PPOTrainerConfig

    target = load_target_config(target_config_path)
    run_request = load_run_config(run_config_path)
    if run_request.target_id != target.id:
        raise RuntimeError(
            f"run config target_id '{run_request.target_id}' does not match target config id '{target.id}'"
        )

    database = Database(db_path)
    database.initialize()
    target_repository = TargetRepository(database)
    target_repository.save(target)
    run_repository = RunRepository(database, artifacts_root=artifacts_root)
    checkpoint_store = CheckpointStore(database)
    run = run_repository.create(run_request)

    trainer = PPOTrainer.for_web_target(
        target,
        run_request,
        artifacts_dir=run.artifacts_dir,
        trainer_config=PPOTrainerConfig(
            total_timesteps=total_timesteps,
            checkpoint_name=checkpoint_name,
        ),
    )
    try:
        result = trainer.train(
            total_timesteps=total_timesteps,
            checkpoint_name=checkpoint_name,
        )
        trainer.load_checkpoint(result.checkpoint_path)
        preview = trainer.preview_action()
        checkpoint_record = checkpoint_store.save(
            run_id=run.run_id,
            step_no=result.total_timesteps,
            path=result.checkpoint_path,
            meta={
                "algorithm": result.algorithm,
                "metadata_path": result.metadata_path,
                "used_action_masking": result.used_action_masking,
                "observation_dim": result.observation_dim,
                "action_dim": result.action_dim,
                "seed": result.seed,
            },
        )
        run = run_repository.update_status(run.run_id, RunStatus.COMPLETED)
        _emit(
            {
                "run_id": run.run_id,
                "status": run.status.value,
                "checkpoint_id": checkpoint_record.checkpoint_id,
                "checkpoint_path": result.checkpoint_path,
                "algorithm": result.algorithm,
                "used_action_masking": result.used_action_masking,
                "total_timesteps": result.total_timesteps,
                "observation_dim": result.observation_dim,
                "action_dim": result.action_dim,
                "preview": preview,
            }
        )
    except Exception as exc:
        run_repository.update_status(run.run_id, RunStatus.FAILED)
        if isinstance(exc, (BrowserSessionError, DOMExtractionError, PPOBackendUnavailableError, ValueError)):
            raise RuntimeError(str(exc)) from exc
        raise
    finally:
        trainer.close()


def _stagnation_smoke(
    config_path: Path,
    *,
    browser: BrowserName | None,
    headed: bool,
    remote_url: str | None,
    max_episode_steps: int,
    steps: int,
    window_size: int,
    no_new_state_steps: int,
    no_new_element_steps: int,
    repeated_ratio_threshold: float,
    failed_action_ratio_threshold: float,
    same_page_ratio_threshold: float,
) -> None:
    target = load_target_config(config_path)
    env = GUIEnv(
        target,
        config=GUIEnvConfig(
            max_episode_steps=max_episode_steps,
            browser=browser.value if browser else None,
            headless=False if headed else None,
            remote_url=remote_url,
        ),
    )
    detector = StagnationDetector(
        StagnationDetectorConfig(
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
            minimum_history=min(window_size, 5),
        )
    )
    try:
        try:
            observation, info = env.reset()
            step_events: list[dict[str, object]] = []
            for _ in range(steps):
                action_map = env.current_action_map()
                candidate = next(
                    (
                        action
                        for action in action_map.actions
                        if action.valid and action.action_type != UIActionType.NOOP
                    ),
                    action_map.actions[-1],
                )
                observation, reward, terminated, truncated, step_info = env.step(candidate.index)
                detector_state = detector.update_from_step(step_info, reward=reward)
                step_events.append(
                    {
                        "step_no": step_info["step_no"],
                        "action_type": step_info["action"]["action_type"] if step_info["action"] else None,
                        "element_uid": step_info["action"]["element_uid"] if step_info["action"] else None,
                        "reward": reward,
                        "new_state": step_info["new_state"],
                        "new_element": step_info["new_element"],
                        "action_success": step_info["action_success"],
                        "fingerprint": step_info["fingerprint"],
                        "stagnation": detector_state.to_info(),
                    }
                )
                if terminated or truncated:
                    break

            _emit(
                {
                    "initial_url": info["url"],
                    "initial_fingerprint": info["fingerprint"],
                    "valid_action_count": info["valid_action_count"],
                    "observation_shapes": {
                        "global_features": list(observation["global_features"].shape),
                        "element_features": list(observation["element_features"].shape),
                    },
                    "detector_config": {
                        "window_size": window_size,
                        "no_new_state_steps": no_new_state_steps,
                        "no_new_element_steps": no_new_element_steps,
                        "repeated_ratio_threshold": repeated_ratio_threshold,
                        "failed_action_ratio_threshold": failed_action_ratio_threshold,
                        "same_page_ratio_threshold": same_page_ratio_threshold,
                    },
                    "steps": step_events,
                    "final_state": detector.current_state().to_info(),
                }
            )
        except (BrowserSessionError, DOMExtractionError) as exc:
            raise RuntimeError(str(exc)) from exc
    finally:
        env.close()


def _semantic_smoke(
    target_config_path: Path,
    run_config_path: Path,
    *,
    steps: int,
    window_size: int,
    no_new_state_steps: int,
    no_new_element_steps: int,
    repeated_ratio_threshold: float,
    failed_action_ratio_threshold: float,
    same_page_ratio_threshold: float,
) -> None:
    target = load_target_config(target_config_path)
    run_request = load_run_config(run_config_path)
    if run_request.target_id != target.id:
        raise RuntimeError(
            f"run config target_id '{run_request.target_id}' does not match target config id '{target.id}'"
        )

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
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
            minimum_history=min(window_size, 5),
        )
    )
    assistant = SemanticAssistant(run_request.semantic_config)
    try:
        try:
            _, info = env.reset()
            semantic_request = None
            semantic_plan = None
            mapped_action_index = None
            step_events: list[dict[str, object]] = []
            last_nonempty_candidates = env.current_candidates(top_n=25)
            last_candidate_url = env.current_page_summary().url

            for _ in range(steps):
                action_map = env.current_action_map()
                candidate = next(
                    (
                        action
                        for action in action_map.actions
                        if action.valid and action.action_type != UIActionType.NOOP
                    ),
                    action_map.actions[-1],
                )
                _, reward, terminated, truncated, step_info = env.step(candidate.index)
                detector_state = detector.update_from_step(step_info, reward=reward)
                current_candidates = env.current_candidates(top_n=25)
                if current_candidates:
                    last_nonempty_candidates = current_candidates
                    last_candidate_url = env.current_page_summary().url
                step_events.append(
                    {
                        "step_no": step_info["step_no"],
                        "action_type": step_info["action"]["action_type"] if step_info["action"] else None,
                        "element_uid": step_info["action"]["element_uid"] if step_info["action"] else None,
                        "reward": reward,
                        "new_state": step_info["new_state"],
                        "new_element": step_info["new_element"],
                        "action_success": step_info["action_success"],
                        "fingerprint": step_info["fingerprint"],
                        "stagnation": detector_state.to_info(),
                    }
                )

                if detector_state.is_stagnant and semantic_request is None:
                    current_page_summary = env.current_page_summary()
                    request_candidates = current_candidates or last_nonempty_candidates
                    if not current_page_summary.actionable_elements and request_candidates and current_page_summary.url == last_candidate_url:
                        current_page_summary = current_page_summary.model_copy(update={"actionable_elements": request_candidates})
                    semantic_request = assistant.build_request(
                        page_summary=current_page_summary,
                        candidates=request_candidates,
                        stagnation_reason=list(detector_state.reason_codes),
                    )
                    semantic_plan = assistant.plan_request(semantic_request)
                    try:
                        mapped_action_index = env.map_semantic_plan_to_action(semantic_plan)
                    except RuntimeError:
                        mapped_action_index = None
                    break

                if terminated or truncated:
                    break

            _emit(
                {
                    "initial_url": info["url"],
                    "initial_fingerprint": info["fingerprint"],
                    "semantic_provider": run_request.semantic_config.provider.value,
                    "semantic_enabled": run_request.semantic_config.enabled,
                    "steps": step_events,
                    "final_stagnation_state": detector.current_state().to_info(),
                    "semantic_request": semantic_request.model_dump(mode="json") if semantic_request else None,
                    "semantic_plan": semantic_plan.model_dump(mode="json") if semantic_plan else None,
                    "mapped_action_index": mapped_action_index,
                }
            )
        except (BrowserSessionError, DOMExtractionError, SemanticPlanningError) as exc:
            raise RuntimeError(str(exc)) from exc
    finally:
        env.close()


def _artifact_smoke(
    target_config_path: Path,
    run_config_path: Path,
    *,
    db_path: Path,
    artifacts_root: Path,
    steps: int,
    window_size: int,
    no_new_state_steps: int,
    no_new_element_steps: int,
    repeated_ratio_threshold: float,
    failed_action_ratio_threshold: float,
    same_page_ratio_threshold: float,
) -> None:
    target = load_target_config(target_config_path)
    run_request = load_run_config(run_config_path)
    if run_request.target_id != target.id:
        raise RuntimeError(
            f"run config target_id '{run_request.target_id}' does not match target config id '{target.id}'"
        )

    database = Database(db_path)
    database.initialize()
    target_repository = TargetRepository(database)
    target_repository.save(target)
    run_repository = RunRepository(database, artifacts_root=artifacts_root)
    run_data_store = RunDataStore(database)
    run = run_repository.create(run_request)
    artifact_store = ArtifactStore(run.artifacts_dir)
    run_logger = RunLogger(run, artifact_store=artifact_store, data_store=run_data_store)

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
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
            minimum_history=min(window_size, 5),
        )
    )
    assistant = SemanticAssistant(run_request.semantic_config)

    semantic_recoveries = 0
    final_status = RunStatus.RUNNING
    summary = None
    manifest = None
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

            for _ in range(steps):
                action_map = env.current_action_map()
                candidate = _select_smoke_action(action_map)
                observation, reward, terminated, truncated, step_info = env.step(candidate.index)
                current_snapshot = env.current_snapshot()
                run_logger.record_step(
                    episode_no=step_info["episode_no"],
                    step_no=step_info["step_no"],
                    snapshot=current_snapshot,
                    observation=observation,
                    info=step_info,
                    reward=reward,
                    action_source=ActionSource.FALLBACK,
                    driver=env.current_driver(),
                )

                detector_state = detector.update_from_step(step_info, reward=reward)
                current_candidates = env.current_candidates(top_n=25)
                if current_candidates:
                    last_nonempty_candidates = current_candidates
                    last_candidate_url = env.current_page_summary().url

                if detector_state.is_stagnant:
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
                            mapped_action = env.map_semantic_plan_to_action(semantic_plan)
                        except RuntimeError:
                            mapped_action = None
                        if mapped_action is not None:
                            observation, reward, terminated, truncated, step_info = env.step(mapped_action)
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
            run = run_repository.update_status(run.run_id, final_status)
        except (BrowserSessionError, DOMExtractionError, SemanticPlanningError, ValueError) as exc:
            final_status = RunStatus.FAILED
            run = run_repository.update_status(run.run_id, final_status)
            current_snapshot = None
            current_driver = None
            try:
                current_snapshot = env.current_snapshot()
            except Exception:
                current_snapshot = None
            try:
                current_driver = env.current_driver()
            except Exception:
                current_driver = None
            if current_snapshot is not None:
                screenshot_path = artifact_store.capture_screenshot(current_driver, episode_no=1, step_no=9999)
                dom_path = artifact_store.write_dom_dump(
                    episode_no=1,
                    step_no=9999,
                    html=str(getattr(current_driver, "page_source", "") or ""),
                )
                run_logger.record_failure(
                    episode_no=1,
                    step_no=int(getattr(detector.current_state(), "step_no", 0) or 0),
                    fingerprint=current_snapshot.fingerprint,
                    page_url=current_snapshot.url,
                    failure_class=exc.__class__.__name__,
                    message=str(exc),
                    screenshot_path=screenshot_path,
                    dom_path=dom_path,
                )
            raise RuntimeError(str(exc)) from exc
    finally:
        summary, manifest = run_logger.finalize(
            status=final_status,
            ended_at=run.ended_at if run.ended_at else run.started_at,
            metadata={"semantic_recoveries": semantic_recoveries},
        )
        env.close()

    _emit(
        {
            "run_id": run.run_id,
            "status": run.status.value,
            "artifacts_dir": run.artifacts_dir,
            "events_path": manifest.events_path,
            "summary_path": artifact_store.summary_path,
            "manifest_path": artifact_store.manifest_path,
            "summary": summary.model_dump(mode="json"),
        }
    )


if typer is not None:
    app = typer.Typer(add_completion=False, help="Bootstrap and operate the research prototype.")

    @app.command("init-db")
    def init_db(db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path")) -> None:
        _init_db(db_path)

    @app.command("register-target")
    def register_target(
        config_path: Path,
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
    ) -> None:
        _register_target(config_path, db_path)

    @app.command("list-targets")
    def list_targets(db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path")) -> None:
        _list_targets(db_path)

    @app.command("show-schemas")
    def show_schemas(output_path: Path | None = typer.Option(None, "--output-path")) -> None:
        _show_schemas(output_path)

    @app.command("healthcheck")
    def healthcheck(db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path")) -> None:
        _healthcheck(db_path)

    @app.command("serve-api")
    def serve_api(
        host: str = typer.Option("127.0.0.1", "--host"),
        port: int = typer.Option(8000, "--port"),
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
        artifacts_root: Path = typer.Option(DEFAULT_ARTIFACTS_ROOT, "--artifacts-root"),
    ) -> None:
        _serve_api(host, port, db_path, artifacts_root)

    @app.command("browser-smoke")
    def browser_smoke(
        config_path: Path,
        browser: BrowserName | None = typer.Option(None, "--browser"),
        headed: bool = typer.Option(False, "--headed"),
        explicit_wait_seconds: float = typer.Option(10.0, "--explicit-wait-seconds"),
        page_load_timeout_seconds: int = typer.Option(30, "--page-load-timeout-seconds"),
        remote_url: str | None = typer.Option(None, "--remote-url"),
    ) -> None:
        _browser_smoke(
            config_path,
            browser=browser,
            headed=headed,
            explicit_wait_seconds=explicit_wait_seconds,
            page_load_timeout_seconds=page_load_timeout_seconds,
            remote_url=remote_url,
        )

    @app.command("dom-smoke")
    def dom_smoke(
        config_path: Path,
        browser: BrowserName | None = typer.Option(None, "--browser"),
        headed: bool = typer.Option(False, "--headed"),
        explicit_wait_seconds: float = typer.Option(10.0, "--explicit-wait-seconds"),
        page_load_timeout_seconds: int = typer.Option(30, "--page-load-timeout-seconds"),
        remote_url: str | None = typer.Option(None, "--remote-url"),
        max_elements: int = typer.Option(128, "--max-elements"),
        include_hidden: bool = typer.Option(False, "--include-hidden"),
    ) -> None:
        _dom_smoke(
            config_path,
            browser=browser,
            headed=headed,
            explicit_wait_seconds=explicit_wait_seconds,
            page_load_timeout_seconds=page_load_timeout_seconds,
            remote_url=remote_url,
            max_elements=max_elements,
            include_hidden=include_hidden,
        )

    @app.command("env-smoke")
    def env_smoke(
        config_path: Path,
        browser: BrowserName | None = typer.Option(None, "--browser"),
        headed: bool = typer.Option(False, "--headed"),
        remote_url: str | None = typer.Option(None, "--remote-url"),
        max_episode_steps: int = typer.Option(8, "--max-episode-steps"),
        steps: int = typer.Option(3, "--steps"),
    ) -> None:
        _env_smoke(
            config_path,
            browser=browser,
            headed=headed,
            remote_url=remote_url,
            max_episode_steps=max_episode_steps,
            steps=steps,
        )

    @app.command("ppo-smoke")
    def ppo_smoke(
        target_config_path: Path,
        run_config_path: Path,
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
        artifacts_root: Path = typer.Option(DEFAULT_ARTIFACTS_ROOT, "--artifacts-root"),
        total_timesteps: int = typer.Option(32, "--total-timesteps"),
        checkpoint_name: str = typer.Option("ppo_baseline", "--checkpoint-name"),
    ) -> None:
        _ppo_smoke(
            target_config_path,
            run_config_path,
            db_path=db_path,
            artifacts_root=artifacts_root,
            total_timesteps=total_timesteps,
            checkpoint_name=checkpoint_name,
        )

    @app.command("stagnation-smoke")
    def stagnation_smoke(
        config_path: Path,
        browser: BrowserName | None = typer.Option(None, "--browser"),
        headed: bool = typer.Option(False, "--headed"),
        remote_url: str | None = typer.Option(None, "--remote-url"),
        max_episode_steps: int = typer.Option(12, "--max-episode-steps"),
        steps: int = typer.Option(8, "--steps"),
        window_size: int = typer.Option(20, "--window-size"),
        no_new_state_steps: int = typer.Option(12, "--no-new-state-steps"),
        no_new_element_steps: int = typer.Option(20, "--no-new-element-steps"),
        repeated_ratio_threshold: float = typer.Option(0.70, "--repeated-ratio-threshold"),
        failed_action_ratio_threshold: float = typer.Option(0.40, "--failed-action-ratio-threshold"),
        same_page_ratio_threshold: float = typer.Option(0.70, "--same-page-ratio-threshold"),
    ) -> None:
        _stagnation_smoke(
            config_path,
            browser=browser,
            headed=headed,
            remote_url=remote_url,
            max_episode_steps=max_episode_steps,
            steps=steps,
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
        )

    @app.command("semantic-smoke")
    def semantic_smoke(
        target_config_path: Path,
        run_config_path: Path,
        steps: int = typer.Option(8, "--steps"),
        window_size: int = typer.Option(20, "--window-size"),
        no_new_state_steps: int = typer.Option(12, "--no-new-state-steps"),
        no_new_element_steps: int = typer.Option(20, "--no-new-element-steps"),
        repeated_ratio_threshold: float = typer.Option(0.70, "--repeated-ratio-threshold"),
        failed_action_ratio_threshold: float = typer.Option(0.40, "--failed-action-ratio-threshold"),
        same_page_ratio_threshold: float = typer.Option(0.70, "--same-page-ratio-threshold"),
    ) -> None:
        _semantic_smoke(
            target_config_path,
            run_config_path,
            steps=steps,
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
        )

    @app.command("artifact-smoke")
    def artifact_smoke(
        target_config_path: Path,
        run_config_path: Path,
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
        artifacts_root: Path = typer.Option(DEFAULT_ARTIFACTS_ROOT, "--artifacts-root"),
        steps: int = typer.Option(8, "--steps"),
        window_size: int = typer.Option(20, "--window-size"),
        no_new_state_steps: int = typer.Option(12, "--no-new-state-steps"),
        no_new_element_steps: int = typer.Option(20, "--no-new-element-steps"),
        repeated_ratio_threshold: float = typer.Option(0.70, "--repeated-ratio-threshold"),
        failed_action_ratio_threshold: float = typer.Option(0.40, "--failed-action-ratio-threshold"),
        same_page_ratio_threshold: float = typer.Option(0.70, "--same-page-ratio-threshold"),
    ) -> None:
        _artifact_smoke(
            target_config_path,
            run_config_path,
            db_path=db_path,
            artifacts_root=artifacts_root,
            steps=steps,
            window_size=window_size,
            no_new_state_steps=no_new_state_steps,
            no_new_element_steps=no_new_element_steps,
            repeated_ratio_threshold=repeated_ratio_threshold,
            failed_action_ratio_threshold=failed_action_ratio_threshold,
            same_page_ratio_threshold=same_page_ratio_threshold,
        )

    @app.command("evaluate-runs")
    def evaluate_runs(
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
        target_id: str | None = typer.Option(None, "--target-id"),
        run_ids: list[str] | None = typer.Option(None, "--run-id"),
        baseline_variant: RunVariant = typer.Option(RunVariant.PPO, "--baseline-variant"),
        proposal_variant: RunVariant = typer.Option(RunVariant.PPO_SEMANTIC, "--proposal-variant"),
        output_dir: Path | None = typer.Option(Path("artifacts/evaluations/latest"), "--output-dir"),
    ) -> None:
        _evaluate_runs(
            db_path=db_path,
            target_id=target_id,
            run_ids=list(run_ids or []),
            baseline_variant=baseline_variant,
            proposal_variant=proposal_variant,
            output_dir=output_dir,
        )

    @app.command("run-experiment")
    def run_experiment(
        plan_path: Path,
        db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db-path"),
        artifacts_root: Path = typer.Option(DEFAULT_ARTIFACTS_ROOT, "--artifacts-root"),
    ) -> None:
        _run_experiment(
            plan_path=plan_path,
            db_path=db_path,
            artifacts_root=artifacts_root,
        )


def _build_argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap the research prototype.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_db = subparsers.add_parser("init-db")
    init_db.add_argument("--db-path", default=str(DEFAULT_DB_PATH))

    register_target = subparsers.add_parser("register-target")
    register_target.add_argument("config_path")
    register_target.add_argument("--db-path", default=str(DEFAULT_DB_PATH))

    list_targets = subparsers.add_parser("list-targets")
    list_targets.add_argument("--db-path", default=str(DEFAULT_DB_PATH))

    show_schemas = subparsers.add_parser("show-schemas")
    show_schemas.add_argument("--output-path", default=None)

    healthcheck = subparsers.add_parser("healthcheck")
    healthcheck.add_argument("--db-path", default=str(DEFAULT_DB_PATH))

    serve_api = subparsers.add_parser("serve-api")
    serve_api.add_argument("--host", default="127.0.0.1")
    serve_api.add_argument("--port", type=int, default=8000)
    serve_api.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    serve_api.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))

    browser_smoke = subparsers.add_parser("browser-smoke")
    browser_smoke.add_argument("config_path")
    browser_smoke.add_argument("--browser", choices=[browser.value for browser in BrowserName], default=None)
    browser_smoke.add_argument("--headed", action="store_true")
    browser_smoke.add_argument("--explicit-wait-seconds", type=float, default=10.0)
    browser_smoke.add_argument("--page-load-timeout-seconds", type=int, default=30)
    browser_smoke.add_argument("--remote-url", default=None)

    dom_smoke = subparsers.add_parser("dom-smoke")
    dom_smoke.add_argument("config_path")
    dom_smoke.add_argument("--browser", choices=[browser.value for browser in BrowserName], default=None)
    dom_smoke.add_argument("--headed", action="store_true")
    dom_smoke.add_argument("--explicit-wait-seconds", type=float, default=10.0)
    dom_smoke.add_argument("--page-load-timeout-seconds", type=int, default=30)
    dom_smoke.add_argument("--remote-url", default=None)
    dom_smoke.add_argument("--max-elements", type=int, default=128)
    dom_smoke.add_argument("--include-hidden", action="store_true")

    env_smoke = subparsers.add_parser("env-smoke")
    env_smoke.add_argument("config_path")
    env_smoke.add_argument("--browser", choices=[browser.value for browser in BrowserName], default=None)
    env_smoke.add_argument("--headed", action="store_true")
    env_smoke.add_argument("--remote-url", default=None)
    env_smoke.add_argument("--max-episode-steps", type=int, default=8)
    env_smoke.add_argument("--steps", type=int, default=3)

    ppo_smoke = subparsers.add_parser("ppo-smoke")
    ppo_smoke.add_argument("target_config_path")
    ppo_smoke.add_argument("run_config_path")
    ppo_smoke.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    ppo_smoke.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))
    ppo_smoke.add_argument("--total-timesteps", type=int, default=32)
    ppo_smoke.add_argument("--checkpoint-name", default="ppo_baseline")

    stagnation_smoke = subparsers.add_parser("stagnation-smoke")
    stagnation_smoke.add_argument("config_path")
    stagnation_smoke.add_argument("--browser", choices=[browser.value for browser in BrowserName], default=None)
    stagnation_smoke.add_argument("--headed", action="store_true")
    stagnation_smoke.add_argument("--remote-url", default=None)
    stagnation_smoke.add_argument("--max-episode-steps", type=int, default=12)
    stagnation_smoke.add_argument("--steps", type=int, default=8)
    stagnation_smoke.add_argument("--window-size", type=int, default=20)
    stagnation_smoke.add_argument("--no-new-state-steps", type=int, default=12)
    stagnation_smoke.add_argument("--no-new-element-steps", type=int, default=20)
    stagnation_smoke.add_argument("--repeated-ratio-threshold", type=float, default=0.70)
    stagnation_smoke.add_argument("--failed-action-ratio-threshold", type=float, default=0.40)
    stagnation_smoke.add_argument("--same-page-ratio-threshold", type=float, default=0.70)

    semantic_smoke = subparsers.add_parser("semantic-smoke")
    semantic_smoke.add_argument("target_config_path")
    semantic_smoke.add_argument("run_config_path")
    semantic_smoke.add_argument("--steps", type=int, default=8)
    semantic_smoke.add_argument("--window-size", type=int, default=20)
    semantic_smoke.add_argument("--no-new-state-steps", type=int, default=12)
    semantic_smoke.add_argument("--no-new-element-steps", type=int, default=20)
    semantic_smoke.add_argument("--repeated-ratio-threshold", type=float, default=0.70)
    semantic_smoke.add_argument("--failed-action-ratio-threshold", type=float, default=0.40)
    semantic_smoke.add_argument("--same-page-ratio-threshold", type=float, default=0.70)

    artifact_smoke = subparsers.add_parser("artifact-smoke")
    artifact_smoke.add_argument("target_config_path")
    artifact_smoke.add_argument("run_config_path")
    artifact_smoke.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    artifact_smoke.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))
    artifact_smoke.add_argument("--steps", type=int, default=8)
    artifact_smoke.add_argument("--window-size", type=int, default=20)
    artifact_smoke.add_argument("--no-new-state-steps", type=int, default=12)
    artifact_smoke.add_argument("--no-new-element-steps", type=int, default=20)
    artifact_smoke.add_argument("--repeated-ratio-threshold", type=float, default=0.70)
    artifact_smoke.add_argument("--failed-action-ratio-threshold", type=float, default=0.40)
    artifact_smoke.add_argument("--same-page-ratio-threshold", type=float, default=0.70)

    evaluate_runs = subparsers.add_parser("evaluate-runs")
    evaluate_runs.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    evaluate_runs.add_argument("--target-id", default=None)
    evaluate_runs.add_argument("--run-id", action="append", default=[])
    evaluate_runs.add_argument("--baseline-variant", choices=[variant.value for variant in RunVariant], default=RunVariant.PPO.value)
    evaluate_runs.add_argument(
        "--proposal-variant",
        choices=[variant.value for variant in RunVariant],
        default=RunVariant.PPO_SEMANTIC.value,
    )
    evaluate_runs.add_argument("--output-dir", default="artifacts/evaluations/latest")

    run_experiment = subparsers.add_parser("run-experiment")
    run_experiment.add_argument("plan_path")
    run_experiment.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    run_experiment.add_argument("--artifacts-root", default=str(DEFAULT_ARTIFACTS_ROOT))

    return parser


def run() -> None:
    """CLI launcher with Typer first and argparse as a safe fallback."""

    configure_logging()
    if typer is not None:
        app()
        return

    parser = _build_argparse()
    args = parser.parse_args()
    command = args.command

    if command == "init-db":
        _init_db(Path(args.db_path))
    elif command == "register-target":
        _register_target(Path(args.config_path), Path(args.db_path))
    elif command == "list-targets":
        _list_targets(Path(args.db_path))
    elif command == "show-schemas":
        _show_schemas(Path(args.output_path) if args.output_path else None)
    elif command == "healthcheck":
        _healthcheck(Path(args.db_path))
    elif command == "serve-api":
        _serve_api(args.host, args.port, Path(args.db_path), Path(args.artifacts_root))
    elif command == "browser-smoke":
        _browser_smoke(
            Path(args.config_path),
            browser=BrowserName(args.browser) if args.browser else None,
            headed=args.headed,
            explicit_wait_seconds=args.explicit_wait_seconds,
            page_load_timeout_seconds=args.page_load_timeout_seconds,
            remote_url=args.remote_url,
        )
    elif command == "dom-smoke":
        _dom_smoke(
            Path(args.config_path),
            browser=BrowserName(args.browser) if args.browser else None,
            headed=args.headed,
            explicit_wait_seconds=args.explicit_wait_seconds,
            page_load_timeout_seconds=args.page_load_timeout_seconds,
            remote_url=args.remote_url,
            max_elements=args.max_elements,
            include_hidden=args.include_hidden,
        )
    elif command == "env-smoke":
        _env_smoke(
            Path(args.config_path),
            browser=BrowserName(args.browser) if args.browser else None,
            headed=args.headed,
            remote_url=args.remote_url,
            max_episode_steps=args.max_episode_steps,
            steps=args.steps,
        )
    elif command == "ppo-smoke":
        _ppo_smoke(
            Path(args.target_config_path),
            Path(args.run_config_path),
            db_path=Path(args.db_path),
            artifacts_root=Path(args.artifacts_root),
            total_timesteps=args.total_timesteps,
            checkpoint_name=args.checkpoint_name,
        )
    elif command == "stagnation-smoke":
        _stagnation_smoke(
            Path(args.config_path),
            browser=BrowserName(args.browser) if args.browser else None,
            headed=args.headed,
            remote_url=args.remote_url,
            max_episode_steps=args.max_episode_steps,
            steps=args.steps,
            window_size=args.window_size,
            no_new_state_steps=args.no_new_state_steps,
            no_new_element_steps=args.no_new_element_steps,
            repeated_ratio_threshold=args.repeated_ratio_threshold,
            failed_action_ratio_threshold=args.failed_action_ratio_threshold,
            same_page_ratio_threshold=args.same_page_ratio_threshold,
        )
    elif command == "semantic-smoke":
        _semantic_smoke(
            Path(args.target_config_path),
            Path(args.run_config_path),
            steps=args.steps,
            window_size=args.window_size,
            no_new_state_steps=args.no_new_state_steps,
            no_new_element_steps=args.no_new_element_steps,
            repeated_ratio_threshold=args.repeated_ratio_threshold,
            failed_action_ratio_threshold=args.failed_action_ratio_threshold,
            same_page_ratio_threshold=args.same_page_ratio_threshold,
        )
    elif command == "artifact-smoke":
        _artifact_smoke(
            Path(args.target_config_path),
            Path(args.run_config_path),
            db_path=Path(args.db_path),
            artifacts_root=Path(args.artifacts_root),
            steps=args.steps,
            window_size=args.window_size,
            no_new_state_steps=args.no_new_state_steps,
            no_new_element_steps=args.no_new_element_steps,
            repeated_ratio_threshold=args.repeated_ratio_threshold,
            failed_action_ratio_threshold=args.failed_action_ratio_threshold,
            same_page_ratio_threshold=args.same_page_ratio_threshold,
        )
    elif command == "evaluate-runs":
        _evaluate_runs(
            db_path=Path(args.db_path),
            target_id=args.target_id,
            run_ids=list(args.run_id or []),
            baseline_variant=RunVariant(args.baseline_variant),
            proposal_variant=RunVariant(args.proposal_variant),
            output_dir=Path(args.output_dir) if args.output_dir else None,
        )
    elif command == "run-experiment":
        _run_experiment(
            plan_path=Path(args.plan_path),
            db_path=Path(args.db_path),
            artifacts_root=Path(args.artifacts_root),
        )
    else:  # pragma: no cover - argparse enforces valid commands
        parser.error(f"unsupported command: {command}")


if __name__ == "__main__":
    run()
