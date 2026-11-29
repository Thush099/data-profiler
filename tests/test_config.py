"""Unit tests for Config threshold overrides loaded from a mapping or JSON file."""

import json
from pathlib import Path

import pytest

from config import Config


def test_from_dict_partial_override_merges_defaults() -> None:
    cfg = Config.from_dict({"zscore_threshold": 2.5})

    assert cfg.zscore_threshold == 2.5
    assert cfg.iqr_multiplier == Config().iqr_multiplier
    assert cfg.max_null_rate_warning == Config().max_null_rate_warning


def test_from_dict_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match=r"unknown config key\(s\): zscore_treshold"):
        Config.from_dict({"zscore_treshold": 2.5})


def test_from_dict_rejects_non_numeric_threshold() -> None:
    with pytest.raises(ValueError, match="must be a number"):
        Config.from_dict({"zscore_threshold": "2.5"})


def test_from_dict_rejects_bad_types_for_text_fields() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        Config.from_dict({"default_input_path": 5})
    with pytest.raises(ValueError, match="strings to strings"):
        Config.from_dict({"remediation_strategy": {"duplicates": 5}})


def test_from_dict_reuses_range_validation() -> None:
    with pytest.raises(ValueError, match="zscore_threshold must be a finite positive"):
        Config.from_dict({"zscore_threshold": -1.0})


def test_from_json_file_overrides_and_defaults(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(
        json.dumps({"max_null_rate_warning": 0.2, "imbalance_ratio_threshold": 0.5}),
        encoding="utf-8",
    )
    cfg = Config.from_json_file(p)

    assert cfg.max_null_rate_warning == 0.2
    assert cfg.imbalance_ratio_threshold == 0.5
    assert cfg.leakage_purity_threshold == Config().leakage_purity_threshold


def test_from_json_file_rejects_non_object(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        Config.from_json_file(p)
