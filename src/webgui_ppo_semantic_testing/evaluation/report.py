"""Report writers for evaluation outputs."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path

from webgui_ppo_semantic_testing.contracts.schemas import EvaluationReport


def render_markdown(report: EvaluationReport) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"- Generated at: `{report.generated_at.isoformat()}`",
        f"- Total runs: `{report.total_runs}`",
        "",
    ]
    for target in report.targets:
        lines.extend(
            [
                f"## Target `{target.target_id}`",
                "",
                f"- Runs: `{target.total_runs}`",
                f"- Global unique states: `{target.global_unique_states}`",
                f"- Global unique elements: `{target.global_unique_elements}`",
                "",
                "| Variant | Seeds | Unique States (mean±std) | Relative Coverage | Unique Elements | Unique App Failures | Stagnation Rate | Escape Success | Action Success | Crash-free Runs |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant in target.variants:
            escape = "NA" if variant.escape_success_rate is None else f"{variant.escape_success_rate:.3f}"
            lines.append(
                "| "
                f"{variant.variant.value} | "
                f"{variant.seeds} | "
                f"{variant.unique_states_mean:.3f}±{variant.unique_states_std:.3f} | "
                f"{variant.relative_coverage:.3f} | "
                f"{variant.unique_elements} | "
                f"{variant.unique_app_failures} | "
                f"{variant.stagnation_rate:.3f} | "
                f"{escape} | "
                f"{variant.action_success_rate:.3f} | "
                f"{variant.crash_free_runs:.3f} |"
            )
        lines.extend(
            [
                "",
                "| Metric | Baseline | Proposal | Delta Absolut | Delta % | Keputusan |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for delta in target.deltas:
            baseline = "NA" if delta.baseline is None else f"{delta.baseline:.3f}"
            proposal = "NA" if delta.proposal is None else f"{delta.proposal:.3f}"
            delta_absolute = "NA" if delta.delta_absolute is None else f"{delta.delta_absolute:.3f}"
            delta_percent = "NA" if delta.delta_percent is None else f"{delta.delta_percent:.3f}"
            lines.append(
                f"| {delta.metric} | {baseline} | {proposal} | {delta_absolute} | {delta_percent} | {delta.decision} |"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_variant_csv(report: EvaluationReport) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "target_id",
            "variant",
            "seeds",
            "unique_states_mean",
            "unique_states_std",
            "relative_coverage",
            "unique_elements",
            "unique_app_failures",
            "stagnation_rate",
            "escape_success_rate",
            "action_success_rate",
            "crash_free_runs",
        ],
    )
    writer.writeheader()
    for target in report.targets:
        for variant in target.variants:
            writer.writerow(
                {
                    "target_id": target.target_id,
                    "variant": variant.variant.value,
                    "seeds": variant.seeds,
                    "unique_states_mean": variant.unique_states_mean,
                    "unique_states_std": variant.unique_states_std,
                    "relative_coverage": variant.relative_coverage,
                    "unique_elements": variant.unique_elements,
                    "unique_app_failures": variant.unique_app_failures,
                    "stagnation_rate": variant.stagnation_rate,
                    "escape_success_rate": variant.escape_success_rate,
                    "action_success_rate": variant.action_success_rate,
                    "crash_free_runs": variant.crash_free_runs,
                }
            )
    return buffer.getvalue()


def render_delta_csv(report: EvaluationReport) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["target_id", "metric", "baseline", "proposal", "delta_absolute", "delta_percent", "decision"],
    )
    writer.writeheader()
    for target in report.targets:
        for delta in target.deltas:
            writer.writerow(
                {
                    "target_id": target.target_id,
                    "metric": delta.metric,
                    "baseline": delta.baseline,
                    "proposal": delta.proposal,
                    "delta_absolute": delta.delta_absolute,
                    "delta_percent": delta.delta_percent,
                    "decision": delta.decision,
                }
            )
    return buffer.getvalue()


def write_report_bundle(report: EvaluationReport, output_dir: str | Path) -> dict[str, str]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    json_path = root / "evaluation_report.json"
    markdown_path = root / "evaluation_report.md"
    variants_csv_path = root / "evaluation_variants.csv"
    deltas_csv_path = root / "evaluation_deltas.csv"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    variants_csv_path.write_text(render_variant_csv(report), encoding="utf-8")
    deltas_csv_path.write_text(render_delta_csv(report), encoding="utf-8")

    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "variants_csv_path": str(variants_csv_path),
        "deltas_csv_path": str(deltas_csv_path),
    }
