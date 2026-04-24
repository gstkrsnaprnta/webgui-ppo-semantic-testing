"""Rule-based stagnation detector for exploration loops."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class StagnationReason(str, Enum):
    NO_NEW_STATE_STREAK = "no_new_state_streak"
    NO_NEW_ELEMENT_STREAK = "no_new_element_streak"
    HIGH_REPEAT_RATIO = "high_repeat_ratio"
    HIGH_FAIL_RATIO = "high_fail_ratio"
    SAME_PAGE_LOOP = "same_page_loop"


class StagnationSuggestedMode(str, Enum):
    CONTINUE = "continue"
    SEMANTIC_RECOVERY = "semantic_recovery"


@dataclass(frozen=True)
class StagnationDetectorConfig:
    window_size: int = 20
    no_new_state_steps: int = 12
    no_new_element_steps: int = 20
    repeated_ratio_threshold: float = 0.70
    failed_action_ratio_threshold: float = 0.40
    same_page_ratio_threshold: float = 0.70
    minimum_history: int = 5

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.no_new_state_steps < 1:
            raise ValueError("no_new_state_steps must be >= 1")
        if self.no_new_element_steps < 1:
            raise ValueError("no_new_element_steps must be >= 1")
        if not 0.0 <= self.repeated_ratio_threshold <= 1.0:
            raise ValueError("repeated_ratio_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.failed_action_ratio_threshold <= 1.0:
            raise ValueError("failed_action_ratio_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.same_page_ratio_threshold <= 1.0:
            raise ValueError("same_page_ratio_threshold must be between 0.0 and 1.0")
        if self.minimum_history < 1:
            raise ValueError("minimum_history must be >= 1")
        if self.minimum_history > self.window_size:
            raise ValueError("minimum_history must be <= window_size")


@dataclass(frozen=True)
class StagnationState:
    step_no: int
    is_stagnant: bool
    reason_codes: tuple[str, ...]
    confidence: float
    suggested_mode: str
    window_size: int
    repeated_ratio: float
    failed_action_ratio: float
    dominant_page_ratio: float
    dominant_page: str | None
    no_new_state_streak: int
    no_new_element_streak: int

    def to_info(self) -> dict[str, object]:
        return {
            "step_no": self.step_no,
            "is_stagnant": self.is_stagnant,
            "reason_codes": list(self.reason_codes),
            "confidence": self.confidence,
            "suggested_mode": self.suggested_mode,
            "window_size": self.window_size,
            "repeated_ratio": self.repeated_ratio,
            "failed_action_ratio": self.failed_action_ratio,
            "dominant_page_ratio": self.dominant_page_ratio,
            "dominant_page": self.dominant_page,
            "no_new_state_streak": self.no_new_state_streak,
            "no_new_element_streak": self.no_new_element_streak,
        }


@dataclass(frozen=True)
class _HistoryEntry:
    step_no: int
    fingerprint: str
    page_key: str
    action_success: bool
    new_state: bool
    new_element: bool
    reward: float | None = None


class StagnationDetector:
    """Track recent exploration progress and flag stagnation using fixed rules."""

    def __init__(self, config: StagnationDetectorConfig | None = None):
        self.config = config or StagnationDetectorConfig()
        self.reset()

    def reset(self) -> None:
        self._history: deque[_HistoryEntry] = deque(maxlen=self.config.window_size)
        self._step_no = 0
        self._no_new_state_streak = 0
        self._no_new_element_streak = 0

    def update(
        self,
        *,
        fingerprint: str,
        action_success: bool,
        new_state: bool,
        new_element: bool,
        page_key: str | None = None,
        reward: float | None = None,
        step_no: int | None = None,
    ) -> StagnationState:
        self._step_no = int(step_no) if step_no is not None else self._step_no + 1
        normalized_page_key = page_key or fingerprint

        self._history.append(
            _HistoryEntry(
                step_no=self._step_no,
                fingerprint=fingerprint,
                page_key=normalized_page_key,
                action_success=bool(action_success),
                new_state=bool(new_state),
                new_element=bool(new_element),
                reward=reward,
            )
        )

        self._no_new_state_streak = 0 if new_state else self._no_new_state_streak + 1
        self._no_new_element_streak = 0 if new_element else self._no_new_element_streak + 1
        return self._evaluate()

    def update_from_step(self, step_info: dict[str, Any], *, reward: float | None = None) -> StagnationState:
        fingerprint = str(step_info.get("fingerprint") or "")
        if not fingerprint:
            raise ValueError("step_info must include a non-empty fingerprint")

        return self.update(
            fingerprint=fingerprint,
            action_success=bool(step_info.get("action_success")),
            new_state=bool(step_info.get("new_state")),
            new_element=bool(step_info.get("new_element")),
            page_key=str(step_info.get("url") or fingerprint),
            reward=reward,
            step_no=int(step_info.get("step_no", self._step_no + 1)),
        )

    def current_state(self) -> StagnationState:
        return self._evaluate()

    def _evaluate(self) -> StagnationState:
        history = list(self._history)
        window_size = len(history)
        fingerprints = [entry.fingerprint for entry in history]
        page_keys = [entry.page_key for entry in history]
        repeated_ratio = 0.0
        failed_action_ratio = 0.0
        dominant_page_ratio = 0.0
        dominant_page: str | None = None

        if window_size > 0:
            repeated_ratio = max(0.0, (window_size - len(set(fingerprints))) / float(window_size))
            failed_action_ratio = (
                sum(1 for entry in history if not entry.action_success) / float(window_size)
            )
            dominant_page, dominant_page_count = Counter(page_keys).most_common(1)[0]
            dominant_page_ratio = dominant_page_count / float(window_size)

        history_ready = window_size >= self.config.minimum_history
        reasons: list[str] = []
        confidence_scores: list[float] = []

        if self._no_new_state_streak >= self.config.no_new_state_steps:
            reasons.append(StagnationReason.NO_NEW_STATE_STREAK.value)
            confidence_scores.append(
                self._streak_confidence(self._no_new_state_streak, self.config.no_new_state_steps)
            )

        if self._no_new_element_streak >= self.config.no_new_element_steps:
            reasons.append(StagnationReason.NO_NEW_ELEMENT_STREAK.value)
            confidence_scores.append(
                self._streak_confidence(self._no_new_element_streak, self.config.no_new_element_steps)
            )

        if history_ready and repeated_ratio > self.config.repeated_ratio_threshold:
            reasons.append(StagnationReason.HIGH_REPEAT_RATIO.value)
            confidence_scores.append(
                self._ratio_confidence(repeated_ratio, self.config.repeated_ratio_threshold)
            )

        if history_ready and failed_action_ratio > self.config.failed_action_ratio_threshold:
            reasons.append(StagnationReason.HIGH_FAIL_RATIO.value)
            confidence_scores.append(
                self._ratio_confidence(failed_action_ratio, self.config.failed_action_ratio_threshold)
            )

        if history_ready and dominant_page_ratio > self.config.same_page_ratio_threshold:
            reasons.append(StagnationReason.SAME_PAGE_LOOP.value)
            confidence_scores.append(
                self._ratio_confidence(dominant_page_ratio, self.config.same_page_ratio_threshold)
            )

        confidence = 0.0
        if confidence_scores:
            confidence = round(min(1.0, sum(confidence_scores) / float(len(confidence_scores))), 3)

        is_stagnant = bool(reasons)
        return StagnationState(
            step_no=self._step_no,
            is_stagnant=is_stagnant,
            reason_codes=tuple(reasons),
            confidence=confidence,
            suggested_mode=(
                StagnationSuggestedMode.SEMANTIC_RECOVERY.value
                if is_stagnant
                else StagnationSuggestedMode.CONTINUE.value
            ),
            window_size=window_size,
            repeated_ratio=round(repeated_ratio, 3),
            failed_action_ratio=round(failed_action_ratio, 3),
            dominant_page_ratio=round(dominant_page_ratio, 3),
            dominant_page=dominant_page,
            no_new_state_streak=self._no_new_state_streak,
            no_new_element_streak=self._no_new_element_streak,
        )

    def _streak_confidence(self, streak: int, threshold: int) -> float:
        overshoot = max(0.0, float(streak - threshold) / float(max(threshold, 1)))
        return min(1.0, 0.5 + overshoot)

    def _ratio_confidence(self, value: float, threshold: float) -> float:
        if threshold >= 1.0:
            return 1.0
        overshoot = max(0.0, (float(value) - float(threshold)) / float(max(1.0 - threshold, 1e-9)))
        return min(1.0, 0.5 + overshoot)
