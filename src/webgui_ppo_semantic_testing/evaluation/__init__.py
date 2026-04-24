"""Evaluation helpers for aggregating run metrics and writing reports."""

from .compare import EvaluationService
from .dedup import element_fingerprint, normalized_failure_group
from .report import render_delta_csv, render_markdown, render_variant_csv, write_report_bundle

__all__ = [
    "EvaluationService",
    "element_fingerprint",
    "normalized_failure_group",
    "render_delta_csv",
    "render_markdown",
    "render_variant_csv",
    "write_report_bundle",
]
