"""Configuration settings for the data profiler, validator, and remediation planner."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Dict, Mapping


@dataclass
class Config:
    """Runtime configuration thresholds and default remediation strategies."""

    iqr_multiplier: float = 1.5
    zscore_threshold: float = 3.0
    max_null_rate_warning: float = 0.05
    imbalance_ratio_threshold: float = 0.20
    leakage_correlation_threshold: float = 0.95
    leakage_purity_threshold: float = 0.98
    default_input_path: str = "data/sample_dirty.csv"
    remediation_strategy: Dict[str, str] = field(
        default_factory=lambda: {
            "duplicates": "drop_duplicates",
            "numeric_missing": "impute_median",
            "categorical_missing": "impute_mode",
            "outliers": "winsorize_iqr",
            "constant_columns": "drop_constant_columns",
            "contract_violations": "quarantine_contract_violations",
        }
    )

    def __post_init__(self) -> None:
        for name in ("iqr_multiplier", "zscore_threshold"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive real, got {value!r}")
        if not 0.0 <= self.max_null_rate_warning <= 1.0:
            raise ValueError("max_null_rate_warning must be between 0 and 1.")
        if not 0.0 < self.imbalance_ratio_threshold <= 1.0:
            raise ValueError("imbalance_ratio_threshold must be in (0, 1].")
        if not 0.0 < self.leakage_correlation_threshold <= 1.0:
            raise ValueError("leakage_correlation_threshold must be in (0, 1].")
        if not 0.0 < self.leakage_purity_threshold <= 1.0:
            raise ValueError("leakage_purity_threshold must be in (0, 1].")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Config":
        """Build a config from a mapping of overrides merged over the defaults.

        Omitted keys keep their defaults, so callers only specify what they want
        to change. Unknown keys and values of the wrong type are rejected so a
        typo cannot silently leave a threshold at its default.
        """
        if not isinstance(data, Mapping):
            raise ValueError(
                "config must be a JSON object mapping setting names to values"
            )
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"unknown config key(s): {', '.join(unknown)}")

        numeric = {
            "iqr_multiplier",
            "zscore_threshold",
            "max_null_rate_warning",
            "imbalance_ratio_threshold",
            "leakage_correlation_threshold",
            "leakage_purity_threshold",
        }
        for key, value in data.items():
            if key in numeric:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(
                        f"config value for {key!r} must be a number; got {value!r}"
                    )
            elif key == "default_input_path":
                if not isinstance(value, str):
                    raise ValueError(
                        f"config value for {key!r} must be a string; got {value!r}"
                    )
            elif key == "remediation_strategy":
                if not isinstance(value, dict) or not all(
                    isinstance(k, str) and isinstance(v, str)
                    for k, v in value.items()
                ):
                    raise ValueError(
                        f"config value for {key!r} must be an object mapping "
                        "strings to strings"
                    )
        return cls(**dict(data))

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Config":
        """Load config overrides from a JSON file (see ``from_dict``)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
