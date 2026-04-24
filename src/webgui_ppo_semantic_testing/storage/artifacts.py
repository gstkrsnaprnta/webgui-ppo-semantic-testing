"""Filesystem-backed artifact storage for run events and browser captures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webgui_ppo_semantic_testing.contracts.schemas import ArtifactManifest, PageSnapshot, RunEvent, RunSummary


class ArtifactStore:
    """Persist per-run JSONL events and browser artifacts on disk."""

    def __init__(self, artifacts_dir: str | Path):
        self.root = Path(artifacts_dir)
        self.logs_dir = self.root / "logs"
        self.screenshots_dir = self.root / "screenshots"
        self.dom_dir = self.root / "dom"
        self.states_dir = self.root / "states"
        self.semantic_dir = self.root / "semantic"
        self.events_path = self.logs_dir / "events.jsonl"
        self.summary_path = self.root / "summary.json"
        self.manifest_path = self.root / "manifest.json"

        for directory in (
            self.root,
            self.logs_dir,
            self.screenshots_dir,
            self.dom_dir,
            self.states_dir,
            self.semantic_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def append_event(self, event: RunEvent) -> str:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.model_dump(mode="json"), ensure_ascii=True) + "\n")
        return str(self.events_path)

    def list_events(self, *, cursor: int = 0, limit: int = 100) -> list[RunEvent]:
        if cursor < 0:
            raise ValueError("cursor must be >= 0")
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if not self.events_path.exists():
            return []

        events: list[RunEvent] = []
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle):
                if line_no < cursor:
                    continue
                if len(events) >= limit:
                    break
                payload = line.strip()
                if not payload:
                    continue
                events.append(RunEvent.model_validate(json.loads(payload)))
        return events

    def write_state_snapshot(self, *, episode_no: int, step_no: int, snapshot: PageSnapshot) -> str:
        path = self.states_dir / self._step_stem(episode_no, step_no, suffix="_snapshot.json")
        path.write_text(
            json.dumps(snapshot.model_dump(mode="json"), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return str(path)

    def write_dom_dump(self, *, episode_no: int, step_no: int, html: str) -> str:
        path = self.dom_dir / self._step_stem(episode_no, step_no, suffix=".html")
        path.write_text(html or "", encoding="utf-8")
        return str(path)

    def capture_screenshot(self, driver: object | None, *, episode_no: int, step_no: int) -> str | None:
        if driver is None or not hasattr(driver, "save_screenshot"):
            return None
        path = self.screenshots_dir / self._step_stem(episode_no, step_no, suffix=".png")
        try:
            saved = bool(driver.save_screenshot(str(path)))
        except Exception:
            return None
        if saved or path.exists():
            return str(path)
        return None

    def write_semantic_payload(
        self,
        *,
        episode_no: int,
        step_no: int,
        request: dict[str, Any],
        response: dict[str, Any] | None,
    ) -> tuple[str, str | None]:
        request_path = self.semantic_dir / self._step_stem(episode_no, step_no, suffix="_request.json")
        request_path.write_text(json.dumps(request, indent=2, ensure_ascii=True), encoding="utf-8")

        response_path: str | None = None
        if response is not None:
            response_file = self.semantic_dir / self._step_stem(episode_no, step_no, suffix="_response.json")
            response_file.write_text(json.dumps(response, indent=2, ensure_ascii=True), encoding="utf-8")
            response_path = str(response_file)
        return str(request_path), response_path

    def write_summary(self, summary: RunSummary | dict[str, Any]) -> str:
        payload = summary.model_dump(mode="json") if isinstance(summary, RunSummary) else dict(summary)
        self.summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        return str(self.summary_path)

    def write_manifest(self, manifest: ArtifactManifest | dict[str, Any]) -> str:
        payload = manifest.model_dump(mode="json") if isinstance(manifest, ArtifactManifest) else dict(manifest)
        self.manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        return str(self.manifest_path)

    def _step_stem(self, episode_no: int, step_no: int, *, suffix: str) -> str:
        return f"ep{episode_no:03d}_step{step_no:04d}{suffix}"
