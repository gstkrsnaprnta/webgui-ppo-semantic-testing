"""SQLite persistence helpers for per-step run data."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from webgui_ppo_semantic_testing.contracts.schemas import ActionSource, PageSnapshot, utc_now

from .database import Database


class RunDataStore:
    """Persist normalized state, action, stagnation, semantic, and failure rows."""

    def __init__(self, database: Database):
        self.database = database

    def save_state(
        self,
        *,
        run_id: str,
        episode_no: int,
        step_no: int,
        snapshot: PageSnapshot,
        features: dict[str, Any],
        screenshot_path: str | None = None,
        dom_path: str | None = None,
        state_id: str | None = None,
    ) -> str:
        record_id = state_id or f"state_{uuid4().hex[:12]}"
        self.database.execute(
            """
            INSERT INTO states (id, run_id, episode_no, step_no, url, title, fingerprint, features_json, screenshot_path, dom_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                run_id,
                episode_no,
                step_no,
                snapshot.url,
                snapshot.title,
                snapshot.fingerprint,
                json.dumps(features, default=str),
                screenshot_path,
                dom_path,
                utc_now().isoformat(),
            ),
        )
        return record_id

    def save_action(
        self,
        *,
        run_id: str,
        episode_no: int,
        step_no: int,
        action_type: str,
        source: ActionSource,
        reward: float,
        element_uid: str | None = None,
        params: dict[str, Any] | None = None,
        success: bool,
        latency_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        action_id: str | None = None,
    ) -> str:
        record_id = action_id or f"act_{uuid4().hex[:12]}"
        self.database.execute(
            """
            INSERT INTO actions (id, run_id, episode_no, step_no, action_type, element_uid, params_json, source, success, latency_ms, reward, error_type, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                run_id,
                episode_no,
                step_no,
                action_type,
                element_uid,
                json.dumps(params or {}, default=str),
                source.value,
                int(success),
                latency_ms,
                reward,
                error_type,
                error_message,
            ),
        )
        return record_id

    def save_stagnation_event(
        self,
        *,
        run_id: str,
        episode_no: int,
        step_no: int,
        repeated_ratio: float,
        failed_action_ratio: float,
        reason_codes: list[str],
        confidence: float,
        event_id: str | None = None,
    ) -> str:
        record_id = event_id or f"stag_{uuid4().hex[:12]}"
        self.database.execute(
            """
            INSERT INTO stagnation_events (id, run_id, episode_no, step_no, repeated_ratio, failed_action_ratio, reason_json, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                run_id,
                episode_no,
                step_no,
                repeated_ratio,
                failed_action_ratio,
                json.dumps(list(reason_codes), default=str),
                confidence,
            ),
        )
        return record_id

    def save_semantic_call(
        self,
        *,
        run_id: str,
        episode_no: int,
        step_no: int,
        provider: str,
        request: dict[str, Any],
        response: dict[str, Any] | None,
        parsed_ok: bool,
        model_name: str | None = None,
        latency_ms: int | None = None,
        token_usage: dict[str, Any] | None = None,
        call_id: str | None = None,
    ) -> str:
        record_id = call_id or f"sem_{uuid4().hex[:12]}"
        self.database.execute(
            """
            INSERT INTO semantic_calls (id, run_id, episode_no, step_no, provider, model_name, request_json, response_json, parsed_ok, latency_ms, token_usage_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                run_id,
                episode_no,
                step_no,
                provider,
                model_name,
                json.dumps(request, default=str),
                json.dumps(response, default=str) if response is not None else None,
                int(parsed_ok),
                latency_ms,
                json.dumps(token_usage or {}, default=str),
            ),
        )
        return record_id

    def save_failure(
        self,
        *,
        run_id: str,
        episode_no: int,
        step_no: int,
        failure_class: str,
        fingerprint: str,
        page_url: str | None = None,
        message: str | None = None,
        stack_top: str | None = None,
        screenshot_path: str | None = None,
        dom_path: str | None = None,
        dedup_group: str | None = None,
        failure_id: str | None = None,
    ) -> str:
        record_id = failure_id or f"fail_{uuid4().hex[:12]}"
        self.database.execute(
            """
            INSERT INTO failures (id, run_id, episode_no, step_no, failure_class, fingerprint, message, stack_top, screenshot_path, dom_path, dedup_group)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                run_id,
                episode_no,
                step_no,
                failure_class,
                fingerprint,
                message,
                stack_top,
                screenshot_path,
                dom_path,
                dedup_group or self._dedup_group(failure_class, page_url, message, stack_top),
            ),
        )
        return record_id

    def list_states_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.database.fetchall(
            "SELECT * FROM states WHERE run_id = ? ORDER BY episode_no ASC, step_no ASC, created_at ASC",
            (run_id,),
        )
        return [self._row_to_dict(row) for row in rows]

    def list_actions_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.database.fetchall(
            "SELECT * FROM actions WHERE run_id = ? ORDER BY episode_no ASC, step_no ASC, id ASC",
            (run_id,),
        )
        return [self._row_to_dict(row) for row in rows]

    def list_stagnation_events_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.database.fetchall(
            "SELECT * FROM stagnation_events WHERE run_id = ? ORDER BY episode_no ASC, step_no ASC, id ASC",
            (run_id,),
        )
        return [self._row_to_dict(row) for row in rows]

    def list_semantic_calls_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.database.fetchall(
            "SELECT * FROM semantic_calls WHERE run_id = ? ORDER BY episode_no ASC, step_no ASC, id ASC",
            (run_id,),
        )
        return [self._row_to_dict(row) for row in rows]

    def list_failures_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.database.fetchall(
            "SELECT * FROM failures WHERE run_id = ? ORDER BY episode_no ASC, step_no ASC, id ASC",
            (run_id,),
        )
        return [self._row_to_dict(row) for row in rows]

    def _dedup_group(
        self,
        failure_class: str,
        page_url: str | None,
        message: str | None,
        stack_top: str | None,
    ) -> str:
        normalized_path = ""
        if page_url:
            normalized_path = urlsplit(page_url).path or "/"
        normalized_message = " ".join((message or "").split())[:240]
        normalized_stack = (stack_top or "").strip()[:240]
        digest = hashlib.sha256(
            "|".join([failure_class, normalized_path, normalized_message, normalized_stack]).encode("utf-8")
        ).hexdigest()
        return digest[:24]

    def _row_to_dict(self, row: object) -> dict[str, Any]:
        return {key: row[key] for key in row.keys()}
