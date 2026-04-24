"""Run-scoped logging helpers that bridge JSONL, DB storage, and artifacts."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionRecord,
    ActionSource,
    ArtifactManifest,
    CoverageDelta,
    LatencyBreakdown,
    PageSnapshot,
    Run,
    RunEvent,
    RunStatus,
    RunSummary,
)
from webgui_ppo_semantic_testing.semantics.stagnation_detector import StagnationState
from webgui_ppo_semantic_testing.storage.artifacts import ArtifactStore
from webgui_ppo_semantic_testing.storage.run_data_store import RunDataStore


class RunLogger:
    """Persist step-level telemetry for a single run."""

    def __init__(
        self,
        run: Run,
        *,
        artifact_store: ArtifactStore,
        data_store: RunDataStore,
        logger: logging.Logger | None = None,
    ):
        self.run = run
        self.artifact_store = artifact_store
        self.data_store = data_store
        self.logger = logger or logging.getLogger("webgui_ppo_semantic_testing.run")

        self._seen_fingerprints: set[str] = set()
        self._seen_urls: set[str] = set()
        self._event_count = 0
        self._semantic_call_count = 0
        self._stagnation_event_count = 0
        self._failure_count = 0
        self._latest_screenshot_path: str | None = None
        self._latest_dom_path: str | None = None
        self._latest_state_path: str | None = None

    def record_initial_state(
        self,
        *,
        episode_no: int,
        snapshot: PageSnapshot,
        observation: object,
        info: dict[str, Any],
        driver: object | None = None,
    ) -> dict[str, str | None]:
        paths = self._capture_artifacts(episode_no=episode_no, step_no=0, snapshot=snapshot, driver=driver)
        self._track_state(snapshot)
        self.data_store.save_state(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=0,
            snapshot=snapshot,
            features=self._state_features(observation=observation, info=info, snapshot=snapshot),
            screenshot_path=paths["screenshot_path"],
            dom_path=paths["dom_path"],
        )
        self.logger.info(
            "initial state captured",
            extra={
                "run_id": self.run.run_id,
                "episode_no": episode_no,
                "step_no": 0,
                "trace_id": uuid4().hex,
            },
        )
        return paths

    def record_step(
        self,
        *,
        episode_no: int,
        step_no: int,
        snapshot: PageSnapshot,
        observation: object,
        info: dict[str, Any],
        reward: float,
        action_source: ActionSource,
        driver: object | None = None,
        trace_id: str | None = None,
    ) -> RunEvent:
        resolved_trace_id = trace_id or uuid4().hex
        paths = self._capture_artifacts(episode_no=episode_no, step_no=step_no, snapshot=snapshot, driver=driver)
        self._track_state(snapshot)

        action_payload = info.get("action") or {}
        action_record = ActionRecord(
            source=action_source,
            action_type=str(action_payload.get("action_type") or "noop"),
            element_uid=action_payload.get("element_uid"),
        )
        latency_act = int(action_payload.get("latency_ms") or 0)
        event = RunEvent(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=step_no,
            trace_id=resolved_trace_id,
            url=snapshot.url,
            fingerprint=snapshot.fingerprint,
            action=action_record,
            reward=reward,
            coverage_delta=CoverageDelta(
                new_state=bool(info.get("new_state")),
                new_element=bool(info.get("new_element")),
            ),
            latency_ms=LatencyBreakdown(
                extract=0,
                act=latency_act,
                total=latency_act,
            ),
            errors=self._event_errors(info),
        )
        self.artifact_store.append_event(event)
        self.data_store.save_state(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=step_no,
            snapshot=snapshot,
            features=self._state_features(observation=observation, info=info, snapshot=snapshot),
            screenshot_path=paths["screenshot_path"],
            dom_path=paths["dom_path"],
        )
        self.data_store.save_action(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=step_no,
            action_type=action_record.action_type,
            element_uid=action_record.element_uid,
            params={"description": action_payload.get("description")},
            source=action_source,
            success=bool(info.get("action_success")),
            latency_ms=latency_act if latency_act > 0 else None,
            reward=reward,
            error_type=info.get("action_error_type"),
            error_message=info.get("action_error_message"),
        )

        self._event_count += 1
        self.logger.info(
            "step recorded",
            extra={
                "run_id": self.run.run_id,
                "episode_no": episode_no,
                "step_no": step_no,
                "trace_id": resolved_trace_id,
            },
        )

        if self._should_record_failure(info):
            self.record_failure(
                episode_no=episode_no,
                step_no=step_no,
                fingerprint=snapshot.fingerprint,
                page_url=snapshot.url,
                failure_class=str(info.get("action_error_type") or "ACTION_FAILURE"),
                message=str(info.get("action_error_message") or info.get("action_error_type") or ""),
                screenshot_path=paths["screenshot_path"],
                dom_path=paths["dom_path"],
                trace_id=resolved_trace_id,
            )
        return event

    def record_stagnation(
        self,
        *,
        episode_no: int,
        state: StagnationState,
        trace_id: str | None = None,
    ) -> None:
        if not state.is_stagnant:
            return
        resolved_trace_id = trace_id or uuid4().hex
        self.data_store.save_stagnation_event(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=state.step_no,
            repeated_ratio=state.repeated_ratio,
            failed_action_ratio=state.failed_action_ratio,
            reason_codes=list(state.reason_codes),
            confidence=state.confidence,
        )
        self._stagnation_event_count += 1
        self.logger.info(
            "stagnation detected",
            extra={
                "run_id": self.run.run_id,
                "episode_no": episode_no,
                "step_no": state.step_no,
                "trace_id": resolved_trace_id,
            },
        )

    def record_semantic_call(
        self,
        *,
        episode_no: int,
        step_no: int,
        provider: str,
        model_name: str | None,
        request_payload: dict[str, Any],
        response_payload: dict[str, Any] | None,
        parsed_ok: bool,
        latency_ms: int | None = None,
        token_usage: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> tuple[str, str | None]:
        resolved_trace_id = trace_id or uuid4().hex
        paths = self.artifact_store.write_semantic_payload(
            episode_no=episode_no,
            step_no=step_no,
            request=request_payload,
            response=response_payload,
        )
        self.data_store.save_semantic_call(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=step_no,
            provider=provider,
            model_name=model_name,
            request=request_payload,
            response=response_payload,
            parsed_ok=parsed_ok,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )
        self._semantic_call_count += 1
        self.logger.info(
            "semantic call recorded",
            extra={
                "run_id": self.run.run_id,
                "episode_no": episode_no,
                "step_no": step_no,
                "trace_id": resolved_trace_id,
            },
        )
        return paths

    def record_failure(
        self,
        *,
        episode_no: int,
        step_no: int,
        fingerprint: str,
        page_url: str | None,
        failure_class: str,
        message: str | None = None,
        stack_top: str | None = None,
        screenshot_path: str | None = None,
        dom_path: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        resolved_trace_id = trace_id or uuid4().hex
        self.data_store.save_failure(
            run_id=self.run.run_id,
            episode_no=episode_no,
            step_no=step_no,
            failure_class=failure_class,
            fingerprint=fingerprint,
            page_url=page_url,
            message=message,
            stack_top=stack_top,
            screenshot_path=screenshot_path,
            dom_path=dom_path,
        )
        self._failure_count += 1
        self.logger.warning(
            "failure recorded",
            extra={
                "run_id": self.run.run_id,
                "episode_no": episode_no,
                "step_no": step_no,
                "trace_id": resolved_trace_id,
            },
        )

    def finalize(
        self,
        *,
        status: RunStatus,
        ended_at,
        metadata: dict[str, Any] | None = None,
        checkpoints: int = 0,
    ) -> tuple[RunSummary, ArtifactManifest]:
        summary = RunSummary(
            run_id=self.run.run_id,
            target_id=self.run.target_id,
            variant=self.run.variant,
            status=status,
            total_steps=self._event_count,
            unique_states=len(self._seen_fingerprints),
            unique_urls=len(self._seen_urls),
            semantic_calls=self._semantic_call_count,
            stagnation_events=self._stagnation_event_count,
            failures=self._failure_count,
            checkpoints=checkpoints,
            started_at=self.run.started_at,
            ended_at=ended_at,
            artifacts_dir=self.run.artifacts_dir,
            metadata=metadata or {},
        )
        summary_path = self.artifact_store.write_summary(summary)
        manifest = ArtifactManifest(
            run_id=self.run.run_id,
            artifacts_dir=self.run.artifacts_dir,
            events_path=str(self.artifact_store.events_path),
            summary_path=summary_path,
            screenshots_dir=str(self.artifact_store.screenshots_dir),
            dom_dir=str(self.artifact_store.dom_dir),
            states_dir=str(self.artifact_store.states_dir),
            semantic_dir=str(self.artifact_store.semantic_dir),
            latest_screenshot_path=self._latest_screenshot_path,
            latest_dom_path=self._latest_dom_path,
            latest_state_path=self._latest_state_path,
        )
        self.artifact_store.write_manifest(manifest)
        self.logger.info(
            "run finalized",
            extra={
                "run_id": self.run.run_id,
                "episode_no": 1,
                "step_no": self._event_count,
                "trace_id": uuid4().hex,
            },
        )
        return summary, manifest

    def _capture_artifacts(
        self,
        *,
        episode_no: int,
        step_no: int,
        snapshot: PageSnapshot,
        driver: object | None,
    ) -> dict[str, str | None]:
        state_path = self.artifact_store.write_state_snapshot(
            episode_no=episode_no,
            step_no=step_no,
            snapshot=snapshot,
        )
        dom_path = self.artifact_store.write_dom_dump(
            episode_no=episode_no,
            step_no=step_no,
            html=str(getattr(driver, "page_source", "") or ""),
        )
        screenshot_path = self.artifact_store.capture_screenshot(
            driver,
            episode_no=episode_no,
            step_no=step_no,
        )
        self._latest_state_path = state_path
        self._latest_dom_path = dom_path
        self._latest_screenshot_path = screenshot_path
        return {
            "state_path": state_path,
            "dom_path": dom_path,
            "screenshot_path": screenshot_path,
        }

    def _state_features(
        self,
        *,
        observation: object,
        info: dict[str, Any],
        snapshot: PageSnapshot,
    ) -> dict[str, Any]:
        return {
            "observation_shapes": self._observation_shapes(observation),
            "page_stats": snapshot.metadata.get("page_stats", {}) if isinstance(snapshot.metadata, dict) else {},
            "actionable_element_count": len(snapshot.actionable_elements),
            "valid_action_count": info.get("valid_action_count"),
            "scroll_y": snapshot.scroll_y,
        }

    def _observation_shapes(self, observation: object) -> dict[str, Any]:
        if isinstance(observation, dict):
            summary: dict[str, Any] = {}
            for key, value in observation.items():
                shape = getattr(value, "shape", None)
                summary[key] = list(shape) if shape is not None else None
            return summary
        shape = getattr(observation, "shape", None)
        return {"observation": list(shape) if shape is not None else None}

    def _event_errors(self, info: dict[str, Any]) -> list[str]:
        error_type = info.get("action_error_type")
        error_message = info.get("action_error_message")
        if error_type and error_message:
            return [f"{error_type}: {error_message}"]
        if error_type:
            return [str(error_type)]
        return []

    def _should_record_failure(self, info: dict[str, Any]) -> bool:
        error_type = str(info.get("action_error_type") or "")
        return bool(error_type) and error_type != "NOOP"

    def _track_state(self, snapshot: PageSnapshot) -> None:
        self._seen_fingerprints.add(snapshot.fingerprint)
        self._seen_urls.add(snapshot.url)
