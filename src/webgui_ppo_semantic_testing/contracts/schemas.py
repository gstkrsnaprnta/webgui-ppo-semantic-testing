"""Pydantic contracts for configuration, runtime records, and semantic planning."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SLUG_PATTERN = r"^[a-z0-9][a-z0-9_-]{2,63}$"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    """Base model with strict contract handling."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class BrowserName(str, Enum):
    CHROME = "chrome"
    CHROMIUM = "chromium"
    FIREFOX = "firefox"
    EDGE = "edge"


class AuthMode(str, Enum):
    NONE = "none"
    PREAUTH_COOKIE = "preauth_cookie"
    SCRIPTED_LOGIN = "scripted_login"


class RunVariant(str, Enum):
    RANDOM = "random"
    PPO = "ppo"
    PPO_SEMANTIC = "ppo_semantic"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


class SemanticMode(str, Enum):
    ON_STAGNATION_ONLY = "on_stagnation_only"
    DISABLED = "disabled"


class SemanticProvider(str, Enum):
    RULE_ENGINE = "rule_engine"
    OPENAI = "openai"


class ActionSource(str, Enum):
    PPO = "ppo"
    SEMANTIC = "semantic"
    FALLBACK = "fallback"
    MANUAL = "manual"


class BudgetConfig(StrictModel):
    max_steps: int = Field(default=1500, ge=1)
    max_minutes: int = Field(default=30, ge=1)


class PPOConfig(StrictModel):
    algo: str = Field(default="ppo", min_length=1)
    use_action_mask: bool = True
    learning_rate: float = Field(default=3e-4, gt=0.0)
    n_steps: int = Field(default=2048, ge=32)
    batch_size: int = Field(default=64, ge=1)
    n_epochs: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.99, gt=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, gt=0.0, le=1.0)
    clip_range: float = Field(default=0.2, gt=0.0)
    vf_coef: float = Field(default=0.5, ge=0.0)


class SemanticConfig(StrictModel):
    enabled: bool = True
    provider: SemanticProvider = SemanticProvider.RULE_ENGINE
    mode: SemanticMode = SemanticMode.ON_STAGNATION_ONLY
    cooldown_steps: int = Field(default=8, ge=0)
    timeout_ms: int = Field(default=5000, ge=100)
    model_name: str | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> "SemanticConfig":
        if not self.enabled:
            self.mode = SemanticMode.DISABLED
        return self


class TargetCreate(StrictModel):
    id: str = Field(pattern=SLUG_PATTERN)
    name: str = Field(min_length=3, max_length=128)
    base_url: str
    start_url: str | None = None
    allowed_domains: list[str] = Field(default_factory=list)
    browser: BrowserName = BrowserName.CHROME
    headless: bool = True
    auth_mode: AuthMode = AuthMode.NONE
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url", "start_url")
    @classmethod
    def validate_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("must be a valid http or https URL")
        return value

    @model_validator(mode="after")
    def normalize_urls(self) -> "TargetCreate":
        if self.start_url is None:
            self.start_url = self.base_url

        base_domain = urlparse(self.base_url).netloc
        normalized_domains = list(dict.fromkeys([*self.allowed_domains, base_domain]))
        self.allowed_domains = [domain for domain in normalized_domains if domain]
        return self


class Target(TargetCreate):
    created_at: datetime = Field(default_factory=utc_now)


class BrowserSessionConfig(StrictModel):
    target_id: str = Field(pattern=SLUG_PATTERN)
    browser: BrowserName = BrowserName.CHROME
    headless: bool = True
    start_url: str
    implicit_wait_seconds: float = Field(default=0.0, ge=0.0, le=0.0)
    explicit_wait_seconds: float = Field(default=10.0, gt=0.0)
    page_load_timeout_seconds: int = Field(default=30, ge=1)
    window_width: int = Field(default=1440, ge=320)
    window_height: int = Field(default=900, ge=240)
    remote_url: str | None = None
    accept_insecure_certs: bool = True

    @field_validator("start_url", "remote_url")
    @classmethod
    def validate_optional_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("must be a valid http or https URL")
        return value

    @classmethod
    def from_target(
        cls,
        target: "TargetCreate",
        *,
        browser: BrowserName | None = None,
        headless: bool | None = None,
        start_url: str | None = None,
        explicit_wait_seconds: float = 10.0,
        page_load_timeout_seconds: int = 30,
        window_width: int = 1440,
        window_height: int = 900,
        remote_url: str | None = None,
        accept_insecure_certs: bool = True,
    ) -> "BrowserSessionConfig":
        return cls(
            target_id=target.id,
            browser=browser or target.browser,
            headless=target.headless if headless is None else headless,
            start_url=start_url or target.start_url or target.base_url,
            explicit_wait_seconds=explicit_wait_seconds,
            page_load_timeout_seconds=page_load_timeout_seconds,
            window_width=window_width,
            window_height=window_height,
            remote_url=remote_url,
            accept_insecure_certs=accept_insecure_certs,
        )


class BrowserSession(StrictModel):
    target_id: str = Field(pattern=SLUG_PATTERN)
    session_id: str = Field(min_length=1)
    browser: BrowserName
    headless: bool
    start_url: str
    current_url: str
    title: str = ""
    started_at: datetime = Field(default_factory=utc_now)
    implicit_wait_seconds: float = Field(default=0.0, ge=0.0)
    explicit_wait_seconds: float = Field(default=10.0, gt=0.0)
    page_load_timeout_seconds: int = Field(default=30, ge=1)
    remote_url: str | None = None
    ready_state: str = "unknown"
    capabilities: dict[str, Any] = Field(default_factory=dict)


class DOMExtractionConfig(StrictModel):
    max_elements: int = Field(default=128, ge=1, le=512)
    include_hidden: bool = False
    max_text_length: int = Field(default=160, ge=16, le=1000)
    max_data_attributes: int = Field(default=12, ge=1, le=64)


class RunCreate(StrictModel):
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant = RunVariant.PPO_SEMANTIC
    seed: int = Field(ge=0)
    browser: BrowserName = BrowserName.CHROME
    headless: bool = True
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    ppo_config: PPOConfig = Field(default_factory=PPOConfig)
    semantic_config: SemanticConfig = Field(default_factory=SemanticConfig)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Run(StrictModel):
    run_id: str = Field(pattern=SLUG_PATTERN)
    status: RunStatus
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant
    seed: int = Field(ge=0)
    browser: BrowserName
    headless: bool
    budget: BudgetConfig
    ppo_config: PPOConfig
    semantic_config: SemanticConfig
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    artifacts_dir: str


class RunDetail(Run):
    """Detailed run view."""


class Bounds(StrictModel):
    x: float = Field(default=0.0, ge=0.0, le=1.0)
    y: float = Field(default=0.0, ge=0.0, le=1.0)
    width: float = Field(default=0.0, ge=0.0, le=1.0)
    height: float = Field(default=0.0, ge=0.0, le=1.0)


class ActionableElement(StrictModel):
    uid: str = Field(min_length=1, max_length=128)
    tag: str = Field(min_length=1, max_length=64)
    type: str | None = None
    role: str | None = None
    accessible_name: str | None = None
    text: str | None = None
    name_attr: str | None = None
    id_attr: str | None = None
    placeholder: str | None = None
    href: str | None = None
    visible: bool = True
    enabled: bool = True
    clickable: bool = False
    checked: bool = False
    required: bool = False
    bounds: Bounds = Field(default_factory=Bounds)
    dom_depth: int = Field(default=0, ge=0)
    dom_path: str | None = None
    data_attributes: dict[str, str] = Field(default_factory=dict)


class PageSnapshot(StrictModel):
    url: str
    title: str = ""
    fingerprint: str = Field(min_length=1)
    scroll_y: float = Field(default=0.0, ge=0.0, le=1.0)
    actionable_elements: list[ActionableElement] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionSuggestion(StrictModel):
    element_uid: str = Field(min_length=1)
    action_type: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)


class InputTemplate(StrictModel):
    element_uid: str = Field(min_length=1)
    semantic_type: str = Field(min_length=1)
    value: str = Field(min_length=1)


class SemanticPlanRequest(StrictModel):
    page_summary: PageSnapshot
    stagnation_reason: list[str] = Field(default_factory=list)
    candidates: list[ActionableElement] = Field(default_factory=list)


class SemanticPlanResponse(StrictModel):
    page_intent: str = Field(min_length=1)
    recommended_actions: list[ActionSuggestion] = Field(default_factory=list)
    input_templates: list[InputTemplate] = Field(default_factory=list)
    should_override_ppo: bool = False


class ActionRecord(StrictModel):
    source: ActionSource
    action_type: str = Field(min_length=1)
    element_uid: str | None = None


class CoverageDelta(StrictModel):
    new_state: bool = False
    new_element: bool = False


class LatencyBreakdown(StrictModel):
    extract: int = Field(default=0, ge=0)
    act: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)


class RunEvent(StrictModel):
    ts: datetime = Field(default_factory=utc_now)
    run_id: str = Field(pattern=SLUG_PATTERN)
    episode_no: int = Field(default=1, ge=1)
    step_no: int = Field(default=0, ge=0)
    trace_id: str = Field(min_length=1)
    url: str
    fingerprint: str = Field(min_length=1)
    action: ActionRecord
    reward: float
    coverage_delta: CoverageDelta = Field(default_factory=CoverageDelta)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    errors: list[str] = Field(default_factory=list)


class ArtifactManifest(StrictModel):
    run_id: str = Field(pattern=SLUG_PATTERN)
    artifacts_dir: str = Field(min_length=1)
    events_path: str = Field(min_length=1)
    summary_path: str = Field(min_length=1)
    screenshots_dir: str = Field(min_length=1)
    dom_dir: str = Field(min_length=1)
    states_dir: str = Field(min_length=1)
    semantic_dir: str = Field(min_length=1)
    latest_screenshot_path: str | None = None
    latest_dom_path: str | None = None
    latest_state_path: str | None = None


class RunSummary(StrictModel):
    run_id: str = Field(pattern=SLUG_PATTERN)
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant
    status: RunStatus
    total_steps: int = Field(default=0, ge=0)
    unique_states: int = Field(default=0, ge=0)
    unique_urls: int = Field(default=0, ge=0)
    semantic_calls: int = Field(default=0, ge=0)
    stagnation_events: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    checkpoints: int = Field(default=0, ge=0)
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    artifacts_dir: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationRequest(StrictModel):
    run_ids: list[str] = Field(default_factory=list)
    target_id: str | None = Field(default=None, pattern=SLUG_PATTERN)
    baseline_variant: RunVariant = RunVariant.PPO
    proposal_variant: RunVariant = RunVariant.PPO_SEMANTIC

    @model_validator(mode="after")
    def validate_scope(self) -> "EvaluationRequest":
        if not self.run_ids and self.target_id is None:
            raise ValueError("either run_ids or target_id must be provided")
        return self


class EvaluationRunMetrics(StrictModel):
    run_id: str = Field(pattern=SLUG_PATTERN)
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant
    seed: int = Field(ge=0)
    status: RunStatus
    total_steps: int = Field(default=0, ge=0)
    unique_states: int = Field(default=0, ge=0)
    unique_elements: int = Field(default=0, ge=0)
    unique_app_failures: int = Field(default=0, ge=0)
    semantic_calls: int = Field(default=0, ge=0)
    stagnation_events: int = Field(default=0, ge=0)
    stagnation_rate: float = Field(default=0.0, ge=0.0)
    escape_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    action_success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    crash_free: bool = False
    state_fingerprints: list[str] = Field(default_factory=list)
    element_fingerprints: list[str] = Field(default_factory=list)
    failure_groups: list[str] = Field(default_factory=list)


class EvaluationVariantMetrics(StrictModel):
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant
    seeds: int = Field(default=0, ge=0)
    run_ids: list[str] = Field(default_factory=list)
    unique_states_mean: float = Field(default=0.0, ge=0.0)
    unique_states_std: float = Field(default=0.0, ge=0.0)
    relative_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_elements: int = Field(default=0, ge=0)
    unique_app_failures: int = Field(default=0, ge=0)
    stagnation_rate: float = Field(default=0.0, ge=0.0)
    escape_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    action_success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    crash_free_runs: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_calls: int = Field(default=0, ge=0)
    total_steps: int = Field(default=0, ge=0)


class EvaluationMetricDelta(StrictModel):
    metric: str = Field(min_length=1)
    baseline: float | None = None
    proposal: float | None = None
    delta_absolute: float | None = None
    delta_percent: float | None = None
    decision: str = Field(default="monitor", min_length=1)


class EvaluationTargetReport(StrictModel):
    target_id: str = Field(pattern=SLUG_PATTERN)
    total_runs: int = Field(default=0, ge=0)
    global_unique_states: int = Field(default=0, ge=0)
    global_unique_elements: int = Field(default=0, ge=0)
    variants: list[EvaluationVariantMetrics] = Field(default_factory=list)
    deltas: list[EvaluationMetricDelta] = Field(default_factory=list)


class EvaluationReport(StrictModel):
    generated_at: datetime = Field(default_factory=utc_now)
    request: EvaluationRequest
    total_runs: int = Field(default=0, ge=0)
    run_metrics: list[EvaluationRunMetrics] = Field(default_factory=list)
    targets: list[EvaluationTargetReport] = Field(default_factory=list)


class ExperimentWarmupMode(str, Enum):
    BROWSER = "browser"
    ENV = "env"


class ExperimentWarmupConfig(StrictModel):
    enabled: bool = True
    mode: ExperimentWarmupMode = ExperimentWarmupMode.ENV
    steps: int = Field(default=1, ge=1, le=16)


class ExperimentVariantSpec(StrictModel):
    variant: RunVariant
    run_config_path: str = Field(min_length=1)
    total_timesteps: int | None = Field(default=None, ge=1)
    rollout_steps: int | None = Field(default=None, ge=1)
    checkpoint_name: str | None = Field(default=None, min_length=1)


class ExperimentTargetSpec(StrictModel):
    target_config_path: str = Field(min_length=1)
    variants: list[ExperimentVariantSpec] = Field(default_factory=list, min_length=1)


class ExperimentExecutionConfig(StrictModel):
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1)
    evaluate_after_run: bool = True
    default_rollout_steps: int = Field(default=8, ge=1)
    evaluation_output_subdir: str = Field(default="latest", min_length=1)

    @field_validator("seeds")
    @classmethod
    def validate_seeds(cls, value: list[int]) -> list[int]:
        normalized = list(dict.fromkeys(int(item) for item in value))
        if any(item < 0 for item in normalized):
            raise ValueError("seeds must be >= 0")
        return normalized


class ExperimentPlan(StrictModel):
    name: str = Field(pattern=SLUG_PATTERN)
    targets: list[ExperimentTargetSpec] = Field(default_factory=list, min_length=1)
    warmup: ExperimentWarmupConfig = Field(default_factory=ExperimentWarmupConfig)
    execution: ExperimentExecutionConfig = Field(default_factory=ExperimentExecutionConfig)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentRunResult(StrictModel):
    run_id: str = Field(pattern=SLUG_PATTERN)
    target_id: str = Field(pattern=SLUG_PATTERN)
    variant: RunVariant
    seed: int = Field(ge=0)
    status: RunStatus
    artifacts_dir: str = Field(min_length=1)
    summary_path: str | None = None
    checkpoint_path: str | None = None
    evaluation_json_path: str | None = None


class ExperimentPlanResult(StrictModel):
    plan_name: str = Field(pattern=SLUG_PATTERN)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    run_results: list[ExperimentRunResult] = Field(default_factory=list)
    evaluation_output_dirs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CheckpointMeta(StrictModel):
    checkpoint_id: str = Field(min_length=1)
    run_id: str = Field(pattern=SLUG_PATTERN)
    step_no: int = Field(default=0, ge=0)
    path: str = Field(min_length=1)
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "TargetCreate": TargetCreate,
    "Target": Target,
    "BrowserSessionConfig": BrowserSessionConfig,
    "BrowserSession": BrowserSession,
    "DOMExtractionConfig": DOMExtractionConfig,
    "RunCreate": RunCreate,
    "Run": Run,
    "RunDetail": RunDetail,
    "CheckpointMeta": CheckpointMeta,
    "PageSnapshot": PageSnapshot,
    "SemanticPlanRequest": SemanticPlanRequest,
    "SemanticPlanResponse": SemanticPlanResponse,
    "RunEvent": RunEvent,
    "ArtifactManifest": ArtifactManifest,
    "RunSummary": RunSummary,
    "EvaluationRequest": EvaluationRequest,
    "EvaluationReport": EvaluationReport,
    "ExperimentPlan": ExperimentPlan,
    "ExperimentPlanResult": ExperimentPlanResult,
}


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schema for the public contracts."""

    return {name: model.model_json_schema() for name, model in SCHEMA_REGISTRY.items()}
