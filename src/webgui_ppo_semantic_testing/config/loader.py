"""Load target and experiment configuration files from disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webgui_ppo_semantic_testing.contracts.schemas import (
    ExperimentPlan,
    RunCreate,
    TargetCreate,
    export_json_schemas,
)

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency fallback
    yaml = None


class ConfigLoaderError(RuntimeError):
    """Raised when a configuration file cannot be loaded or validated."""


def _read_mapping(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigLoaderError(f"config file does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    raw_text = file_path.read_text(encoding="utf-8")

    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ConfigLoaderError("PyYAML is required to load YAML configs")
        data = yaml.safe_load(raw_text)
    else:
        raise ConfigLoaderError(f"unsupported config extension: {suffix}")

    if not isinstance(data, dict):
        raise ConfigLoaderError("config root must be a JSON/YAML object")
    return data


def load_target_config(path: str | Path) -> TargetCreate:
    """Load and validate target configuration."""

    return TargetCreate.model_validate(_read_mapping(path))


def load_run_config(path: str | Path) -> RunCreate:
    """Load and validate run configuration."""

    return RunCreate.model_validate(_read_mapping(path))


def load_experiment_plan(path: str | Path) -> ExperimentPlan:
    """Load and validate an experiment plan."""

    return ExperimentPlan.model_validate(_read_mapping(path))


def export_schemas(output_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Export contract schemas and optionally persist them to disk."""

    schemas = export_json_schemas()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schemas, indent=2), encoding="utf-8")
    return schemas
