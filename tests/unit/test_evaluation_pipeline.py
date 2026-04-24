from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from webgui_ppo_semantic_testing.api.app import create_app
from webgui_ppo_semantic_testing.cli import main
from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionRecord,
    ActionSource,
    ActionableElement,
    Bounds,
    CoverageDelta,
    EvaluationRequest,
    LatencyBreakdown,
    PageSnapshot,
    RunCreate,
    RunEvent,
    RunStatus,
    RunVariant,
    SemanticConfig,
    TargetCreate,
)
from webgui_ppo_semantic_testing.evaluation import EvaluationService
from webgui_ppo_semantic_testing.storage import ArtifactStore, Database, RunDataStore, RunRepository, TargetRepository


def _element(uid: str, label: str) -> ActionableElement:
    return ActionableElement(
        uid=uid,
        tag="button",
        accessible_name=label,
        text=label,
        clickable=True,
        bounds=Bounds(width=0.3, height=0.1),
        data_attributes={"testid": uid},
    )


def _seed_run(
    *,
    database: Database,
    artifacts_root: Path,
    variant: RunVariant,
    seed: int,
    status: RunStatus,
    state_fingerprints: list[str],
    element_labels: list[str],
    action_success_pattern: list[bool],
    stagnation_steps: list[int],
    semantic_call_steps: list[int],
    semantic_success_steps: list[int],
    failure_groups: list[str],
):
    run_repository = RunRepository(database, artifacts_root=artifacts_root)
    data_store = RunDataStore(database)
    run = run_repository.create(
        RunCreate(
            target_id="demo_target",
            variant=variant,
            seed=seed,
            semantic_config=SemanticConfig(enabled=variant == RunVariant.PPO_SEMANTIC),
        )
    )
    artifact_store = ArtifactStore(run.artifacts_dir)
    elements = [_element(f"el_{index}", label) for index, label in enumerate(element_labels, start=1)]

    for index, fingerprint in enumerate(state_fingerprints):
        snapshot = PageSnapshot(
            url=f"https://example.com/{fingerprint}",
            title=fingerprint.upper(),
            fingerprint=fingerprint,
            actionable_elements=elements,
            metadata={"page_stats": {"buttons": len(elements), "inputs": 0}},
        )
        state_path = artifact_store.write_state_snapshot(episode_no=1, step_no=index, snapshot=snapshot)
        dom_path = artifact_store.write_dom_dump(
            episode_no=1,
            step_no=index,
            html=f"<html><body>{fingerprint}</body></html>",
        )
        data_store.save_state(
            run_id=run.run_id,
            episode_no=1,
            step_no=index,
            snapshot=snapshot,
            features={"page_stats": {"buttons": len(elements)}},
            screenshot_path=None,
            dom_path=dom_path,
        )
        assert Path(state_path).exists()

    for step_no, success in enumerate(action_success_pattern, start=1):
        source = ActionSource.FALLBACK
        if step_no in semantic_success_steps:
            source = ActionSource.SEMANTIC
        data_store.save_action(
            run_id=run.run_id,
            episode_no=1,
            step_no=step_no,
            action_type="click",
            element_uid=elements[min(step_no - 1, len(elements) - 1)].uid if elements else None,
            params={"description": f"click step {step_no}"},
            source=source,
            success=success,
            latency_ms=10 + step_no,
            reward=1.0 if success else -0.2,
            error_type=None if success else "ElementClickInterceptedException",
            error_message=None if success else "overlapped",
        )
        artifact_store.append_event(
            RunEvent(
                run_id=run.run_id,
                episode_no=1,
                step_no=step_no,
                trace_id=f"trace-{run.run_id}-{step_no}",
                url=f"https://example.com/{state_fingerprints[min(step_no - 1, len(state_fingerprints) - 1)]}",
                fingerprint=state_fingerprints[min(step_no - 1, len(state_fingerprints) - 1)],
                action=ActionRecord(source=source, action_type="click", element_uid=elements[0].uid if elements else None),
                reward=1.0 if success else -0.2,
                coverage_delta=CoverageDelta(
                    new_state=step_no in semantic_success_steps,
                    new_element=False,
                ),
                latency_ms=LatencyBreakdown(extract=5, act=10 + step_no, total=15 + step_no),
                errors=[] if success else ["ElementClickInterceptedException"],
            )
        )

    for step_no in stagnation_steps:
        data_store.save_stagnation_event(
            run_id=run.run_id,
            episode_no=1,
            step_no=step_no,
            repeated_ratio=0.8,
            failed_action_ratio=0.5,
            reason_codes=["same_page_loop"],
            confidence=0.9,
        )

    for step_no in semantic_call_steps:
        data_store.save_semantic_call(
            run_id=run.run_id,
            episode_no=1,
            step_no=step_no,
            provider="rule_engine",
            model_name=None,
            request={"page_summary": {"url": "https://example.com/login"}},
            response={"page_intent": "login", "should_override_ppo": True},
            parsed_ok=True,
        )

    for index, failure_group in enumerate(failure_groups, start=1):
        data_store.save_failure(
            run_id=run.run_id,
            episode_no=1,
            step_no=index,
            failure_class="APP_JS_ERROR",
            fingerprint=state_fingerprints[min(index - 1, len(state_fingerprints) - 1)],
            page_url=f"https://example.com/{state_fingerprints[min(index - 1, len(state_fingerprints) - 1)]}",
            message=f"failure {index}",
            screenshot_path=None,
            dom_path=None,
            dedup_group=failure_group,
        )

    run = run_repository.update_status(run.run_id, status)
    return run


def _seed_evaluation_fixture(db_path: Path, artifacts_root: Path) -> tuple[Database, list[str]]:
    database = Database(db_path)
    database.initialize()
    target_repository = TargetRepository(database)
    target_repository.save(
        TargetCreate(
            id="demo_target",
            name="Demo Target",
            base_url="https://example.com",
        )
    )

    baseline_run = _seed_run(
        database=database,
        artifacts_root=artifacts_root,
        variant=RunVariant.PPO,
        seed=1,
        status=RunStatus.FAILED,
        state_fingerprints=["fp_a", "fp_b"],
        element_labels=["Login", "Forgot Password"],
        action_success_pattern=[True, False],
        stagnation_steps=[2],
        semantic_call_steps=[],
        semantic_success_steps=[],
        failure_groups=["fail_a"],
    )
    proposal_run = _seed_run(
        database=database,
        artifacts_root=artifacts_root,
        variant=RunVariant.PPO_SEMANTIC,
        seed=2,
        status=RunStatus.COMPLETED,
        state_fingerprints=["fp_a", "fp_b", "fp_c"],
        element_labels=["Login", "Forgot Password", "Search"],
        action_success_pattern=[True, True, True],
        stagnation_steps=[2],
        semantic_call_steps=[2],
        semantic_success_steps=[3],
        failure_groups=["fail_a", "fail_b"],
    )
    return database, [baseline_run.run_id, proposal_run.run_id]


def test_evaluation_service_aggregates_relative_coverage_and_deltas(db_path: Path, tmp_path: Path) -> None:
    database, _ = _seed_evaluation_fixture(db_path, tmp_path / "artifacts")
    service = EvaluationService(database)

    report = service.build_report(
        EvaluationRequest(
            target_id="demo_target",
            baseline_variant=RunVariant.PPO,
            proposal_variant=RunVariant.PPO_SEMANTIC,
        )
    )

    assert report.total_runs == 2
    assert len(report.targets) == 1
    target_report = report.targets[0]
    assert target_report.global_unique_states == 3
    variants = {item.variant.value: item for item in target_report.variants}
    assert variants["ppo"].relative_coverage == 0.666667
    assert variants["ppo_semantic"].relative_coverage == 1.0
    assert variants["ppo_semantic"].escape_success_rate == 1.0
    deltas = {item.metric: item for item in target_report.deltas}
    assert deltas["relative_coverage"].decision == "accept"
    assert deltas["stagnation_rate"].decision == "accept"
    assert deltas["action_success_rate"].decision == "accept"
    assert deltas["escape_success_rate"].decision == "monitor"


def test_evaluate_runs_writes_report_bundle(
    db_path: Path,
    tmp_path: Path,
    capsys,
) -> None:
    _seed_evaluation_fixture(db_path, tmp_path / "artifacts")
    output_dir = tmp_path / "reports"

    main._evaluate_runs(
        db_path=db_path,
        target_id="demo_target",
        run_ids=[],
        baseline_variant=RunVariant.PPO,
        proposal_variant=RunVariant.PPO_SEMANTIC,
        output_dir=output_dir,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["total_runs"] == 2
    assert Path(payload["output_paths"]["json_path"]).exists()
    assert Path(payload["output_paths"]["markdown_path"]).exists()
    assert Path(payload["output_paths"]["variants_csv_path"]).exists()
    assert Path(payload["output_paths"]["deltas_csv_path"]).exists()


def test_evaluation_compare_endpoint_returns_report(db_path: Path, tmp_path: Path) -> None:
    _seed_evaluation_fixture(db_path, tmp_path / "artifacts")
    app = create_app(database_path=db_path, artifacts_root=tmp_path / "artifacts")
    client = TestClient(app)

    response = client.post(
        "/api/v1/evaluations/compare",
        json={
            "target_id": "demo_target",
            "baseline_variant": "ppo",
            "proposal_variant": "ppo_semantic",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_runs"] == 2
    assert payload["targets"][0]["target_id"] == "demo_target"
    assert payload["targets"][0]["variants"][1]["variant"] == "ppo_semantic"
