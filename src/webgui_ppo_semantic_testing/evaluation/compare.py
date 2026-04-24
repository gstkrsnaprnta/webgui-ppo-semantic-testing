"""Evaluation pipeline for aggregating run artifacts and comparing variants."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from urllib.parse import urlsplit

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionSource,
    EvaluationMetricDelta,
    EvaluationReport,
    EvaluationRequest,
    EvaluationRunMetrics,
    EvaluationTargetReport,
    EvaluationVariantMetrics,
    PageSnapshot,
    Run,
    RunVariant,
)
from webgui_ppo_semantic_testing.storage import ArtifactStore, Database, RunDataStore, RunRepository

from .dedup import element_fingerprint, normalized_failure_group


class EvaluationService:
    """Aggregate stored run evidence into comparable experiment reports."""

    def __init__(self, database: Database):
        self.database = database
        self.run_repository = RunRepository(database)
        self.run_data_store = RunDataStore(database)

    def build_report(self, request: EvaluationRequest) -> EvaluationReport:
        runs = self._resolve_runs(request)
        run_metrics = [self._collect_run_metrics(run) for run in runs]
        targets = self._aggregate_targets(run_metrics, request)
        return EvaluationReport(
            request=request,
            total_runs=len(run_metrics),
            run_metrics=run_metrics,
            targets=targets,
        )

    def _resolve_runs(self, request: EvaluationRequest) -> list[Run]:
        resolved: list[Run] = []
        seen: set[str] = set()

        for run_id in request.run_ids:
            run = self.run_repository.get(run_id)
            if run is not None and run.run_id not in seen:
                resolved.append(run)
                seen.add(run.run_id)

        if request.target_id is not None:
            for run in self.run_repository.list(target_id=request.target_id):
                if run.run_id not in seen:
                    resolved.append(run)
                    seen.add(run.run_id)
        return resolved

    def _collect_run_metrics(self, run: Run) -> EvaluationRunMetrics:
        state_rows = self.run_data_store.list_states_for_run(run.run_id)
        action_rows = self.run_data_store.list_actions_for_run(run.run_id)
        stagnation_rows = self.run_data_store.list_stagnation_events_for_run(run.run_id)
        semantic_rows = self.run_data_store.list_semantic_calls_for_run(run.run_id)
        failure_rows = self.run_data_store.list_failures_for_run(run.run_id)

        state_fingerprints = sorted({str(row["fingerprint"]) for row in state_rows if row.get("fingerprint")})
        element_fingerprints = sorted(self._load_element_fingerprints(run.artifacts_dir))
        failure_groups = sorted(self._resolve_failure_groups(failure_rows))

        total_actions = len(action_rows)
        successful_actions = sum(int(row["success"]) for row in action_rows)
        action_success_rate = successful_actions / float(total_actions) if total_actions > 0 else 0.0
        total_steps = total_actions
        stagnation_rate = len(stagnation_rows) / float(max(total_steps, 1))

        semantic_calls = len(semantic_rows)
        semantic_successes = self._count_semantic_successes(run)
        escape_success_rate = None
        if semantic_calls > 0:
            escape_success_rate = min(semantic_successes, semantic_calls) / float(semantic_calls)

        return EvaluationRunMetrics(
            run_id=run.run_id,
            target_id=run.target_id,
            variant=run.variant,
            seed=run.seed,
            status=run.status,
            total_steps=total_steps,
            unique_states=len(state_fingerprints),
            unique_elements=len(element_fingerprints),
            unique_app_failures=len(failure_groups),
            semantic_calls=semantic_calls,
            stagnation_events=len(stagnation_rows),
            stagnation_rate=round(stagnation_rate, 6),
            escape_success_rate=round(escape_success_rate, 6) if escape_success_rate is not None else None,
            action_success_rate=round(action_success_rate, 6),
            crash_free=run.status.value == "completed",
            state_fingerprints=state_fingerprints,
            element_fingerprints=element_fingerprints,
            failure_groups=failure_groups,
        )

    def _aggregate_targets(
        self,
        run_metrics: list[EvaluationRunMetrics],
        request: EvaluationRequest,
    ) -> list[EvaluationTargetReport]:
        grouped: dict[str, list[EvaluationRunMetrics]] = defaultdict(list)
        for metrics in run_metrics:
            grouped[metrics.target_id].append(metrics)

        reports: list[EvaluationTargetReport] = []
        for target_id in sorted(grouped.keys()):
            target_runs = grouped[target_id]
            global_states = set().union(*(set(item.state_fingerprints) for item in target_runs)) if target_runs else set()
            global_elements = (
                set().union(*(set(item.element_fingerprints) for item in target_runs)) if target_runs else set()
            )

            variants: list[EvaluationVariantMetrics] = []
            by_variant: dict[RunVariant, list[EvaluationRunMetrics]] = defaultdict(list)
            for metrics in target_runs:
                by_variant[metrics.variant].append(metrics)

            for variant in sorted(by_variant.keys(), key=lambda item: item.value):
                variant_runs = by_variant[variant]
                variant_states = set().union(*(set(item.state_fingerprints) for item in variant_runs))
                variant_elements = set().union(*(set(item.element_fingerprints) for item in variant_runs))
                variant_failures = set().union(*(set(item.failure_groups) for item in variant_runs))
                unique_states_values = [item.unique_states for item in variant_runs]
                total_steps = sum(item.total_steps for item in variant_runs)
                total_stagnation = sum(item.stagnation_events for item in variant_runs)
                total_semantic_calls = sum(item.semantic_calls for item in variant_runs)
                total_semantic_successes = sum(
                    int(round((item.escape_success_rate or 0.0) * item.semantic_calls))
                    for item in variant_runs
                )
                total_actions_success = sum(item.action_success_rate * item.total_steps for item in variant_runs)
                completed_runs = sum(1 for item in variant_runs if item.crash_free)

                variants.append(
                    EvaluationVariantMetrics(
                        target_id=target_id,
                        variant=variant,
                        seeds=len(variant_runs),
                        run_ids=[item.run_id for item in variant_runs],
                        unique_states_mean=round(mean(unique_states_values), 6) if unique_states_values else 0.0,
                        unique_states_std=round(pstdev(unique_states_values), 6) if len(unique_states_values) > 1 else 0.0,
                        relative_coverage=round(len(variant_states) / float(max(len(global_states), 1)), 6),
                        unique_elements=len(variant_elements),
                        unique_app_failures=len(variant_failures),
                        stagnation_rate=round(total_stagnation / float(max(total_steps, 1)), 6),
                        escape_success_rate=(
                            round(total_semantic_successes / float(total_semantic_calls), 6)
                            if total_semantic_calls > 0
                            else None
                        ),
                        action_success_rate=round(total_actions_success / float(max(total_steps, 1)), 6),
                        crash_free_runs=round(completed_runs / float(max(len(variant_runs), 1)), 6),
                        semantic_calls=total_semantic_calls,
                        total_steps=total_steps,
                    )
                )

            reports.append(
                EvaluationTargetReport(
                    target_id=target_id,
                    total_runs=len(target_runs),
                    global_unique_states=len(global_states),
                    global_unique_elements=len(global_elements),
                    variants=variants,
                    deltas=self._build_deltas(
                        baseline=self._find_variant(variants, request.baseline_variant),
                        proposal=self._find_variant(variants, request.proposal_variant),
                    ),
                )
            )
        return reports

    def _find_variant(
        self,
        variants: list[EvaluationVariantMetrics],
        variant: RunVariant,
    ) -> EvaluationVariantMetrics | None:
        for metrics in variants:
            if metrics.variant == variant:
                return metrics
        return None

    def _build_deltas(
        self,
        *,
        baseline: EvaluationVariantMetrics | None,
        proposal: EvaluationVariantMetrics | None,
    ) -> list[EvaluationMetricDelta]:
        specs = [
            ("relative_coverage", True, False),
            ("unique_app_failures", True, False),
            ("stagnation_rate", False, False),
            ("escape_success_rate", True, True),
            ("action_success_rate", True, False),
            ("crash_free_runs", True, False),
        ]
        deltas: list[EvaluationMetricDelta] = []
        for metric_name, higher_is_better, monitor_if_missing in specs:
            baseline_value = getattr(baseline, metric_name) if baseline is not None else None
            proposal_value = getattr(proposal, metric_name) if proposal is not None else None
            if baseline_value is None or proposal_value is None:
                deltas.append(
                    EvaluationMetricDelta(
                        metric=metric_name,
                        baseline=baseline_value,
                        proposal=proposal_value,
                        decision="monitor" if monitor_if_missing else "reject",
                    )
                )
                continue

            baseline_float = float(baseline_value)
            proposal_float = float(proposal_value)
            delta_absolute = proposal_float - baseline_float
            delta_percent = self._improvement_percent(
                baseline_float=baseline_float,
                proposal_float=proposal_float,
                higher_is_better=higher_is_better,
            )
            accepted = proposal_float >= baseline_float if higher_is_better else proposal_float <= baseline_float
            deltas.append(
                EvaluationMetricDelta(
                    metric=metric_name,
                    baseline=baseline_float,
                    proposal=proposal_float,
                    delta_absolute=round(delta_absolute, 6),
                    delta_percent=round(delta_percent, 6),
                    decision="accept" if accepted else "reject",
                )
            )
        return deltas

    def _improvement_percent(
        self,
        *,
        baseline_float: float,
        proposal_float: float,
        higher_is_better: bool,
    ) -> float:
        epsilon = 1e-9
        if higher_is_better:
            return ((proposal_float - baseline_float) / (baseline_float + epsilon)) * 100.0
        return ((baseline_float - proposal_float) / (baseline_float + epsilon)) * 100.0

    def _count_semantic_successes(self, run: Run) -> int:
        store = ArtifactStore(run.artifacts_dir)
        events = store.list_events(limit=1_000_000)
        successes = 0
        for event in events:
            if event.action.source != ActionSource.SEMANTIC:
                continue
            if event.coverage_delta.new_state or event.coverage_delta.new_element or event.reward > 0:
                successes += 1
        return successes

    def _load_element_fingerprints(self, artifacts_dir: str) -> set[str]:
        state_dir = Path(artifacts_dir) / "states"
        fingerprints: set[str] = set()
        if not state_dir.exists():
            return fingerprints
        for path in sorted(state_dir.glob("*_snapshot.json")):
            try:
                snapshot = PageSnapshot.model_validate(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            for element in snapshot.actionable_elements:
                fingerprints.add(element_fingerprint(element))
        return fingerprints

    def _resolve_failure_groups(self, failure_rows: list[dict[str, Any]]) -> set[str]:
        resolved: set[str] = set()
        for row in failure_rows:
            dedup_group = str(row.get("dedup_group") or "")
            if dedup_group:
                resolved.add(dedup_group)
                continue
            dom_path = str(row.get("dom_path") or "")
            url_path = urlsplit(dom_path).path if dom_path else ""
            resolved.add(
                normalized_failure_group(
                    failure_class=str(row.get("failure_class") or "UNKNOWN"),
                    url_path=url_path,
                    message=str(row.get("message") or ""),
                    stack_top=str(row.get("stack_top") or ""),
                )
            )
        return resolved
