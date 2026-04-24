from __future__ import annotations

from pathlib import Path

import pytest

from webgui_ppo_semantic_testing.config.loader import ConfigLoaderError, export_schemas, load_target_config


def test_load_target_config_from_json(sample_target_file: Path) -> None:
    target = load_target_config(sample_target_file)

    assert target.id == "demo_target"
    assert target.start_url == "https://example.com"
    assert "example.com" in target.allowed_domains


def test_load_target_config_rejects_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(ConfigLoaderError):
        load_target_config(path)


def test_export_schemas_writes_json_file(tmp_path: Path) -> None:
    output_path = tmp_path / "schemas.json"

    payload = export_schemas(output_path)

    assert output_path.exists()
    assert "TargetCreate" in payload
    assert "RunCreate" in payload
