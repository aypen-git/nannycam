"""Central configuration — tunable thresholds loaded from environment variables."""

from __future__ import annotations

import sys
from typing import Any

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Raised when pipeline configuration is missing, mistyped, or out of range."""


class PipelineConfig(BaseSettings):
    """Tunable detection-logic thresholds for the baby-monitoring pipeline.

    Values are read from environment variables (see ``.env.example``) with the
    defaults below when unset.  Instantiate via :func:`load_config` so validation
    errors are formatted for operators.

    Cross-field rule: ``isolation_tier2_minutes`` must be strictly greater than
    ``isolation_tier1_minutes``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    yolo_model_path: str | None = Field(
        default=None,
        description=(
            "Path to a fine-tuned baby/adult YOLO checkpoint. Unset or missing "
            "falls back to pretrained COCO YOLOv8n with a size heuristic — see "
            "PersonBabyDetector."
        ),
    )
    isolation_tier1_minutes: float = Field(
        default=5.0,
        gt=0,
        le=1440,
        description="Minutes baby alone before tier-1 isolation alert.",
    )
    isolation_tier2_minutes: float = Field(
        default=15.0,
        gt=0,
        le=1440,
        description="Minutes baby alone before tier-2 isolation alert.",
    )
    cry_gap_seconds: float = Field(
        default=10.0,
        gt=0,
        le=600,
        description="Silence gap (seconds) that ends a cry episode.",
    )
    cry_accumulation_threshold_seconds: float = Field(
        default=30.0,
        gt=0,
        le=3600,
        description="Accumulated cry duration (seconds) to trigger unattended-crying alert.",
    )
    impact_proximity_radius_px: float = Field(
        default=80.0,
        gt=0,
        le=2000,
        description="Max wrist-to-baby pixel distance for proximity gate.",
    )
    impact_velocity_threshold: float = Field(
        default=120.0,
        gt=0,
        le=5000,
        description="Min per-frame keypoint displacement (pixels) for velocity gate.",
    )
    impact_recoil_window_frames: int = Field(
        default=10,
        ge=1,
        le=120,
        description="Frames after velocity spike to check baby recoil.",
    )

    @field_validator("impact_recoil_window_frames", mode="before")
    @classmethod
    def _coerce_recoil_frames(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip() == "":
            raise ValueError("must be a positive integer, got empty string")
        return value

    @model_validator(mode="after")
    def _tier2_exceeds_tier1(self) -> PipelineConfig:
        if self.isolation_tier2_minutes <= self.isolation_tier1_minutes:
            raise ValueError(
                "isolation_tier2_minutes must be greater than isolation_tier1_minutes "
                f"(got tier1={self.isolation_tier1_minutes}, tier2={self.isolation_tier2_minutes})"
            )
        return self


def _format_validation_error(exc: ValidationError) -> str:
    lines = ["Pipeline configuration is invalid:"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"])
        env_hint = loc.upper()
        msg = err["msg"]
        if err["type"] == "missing":
            lines.append(f"  • {loc} ({env_hint}): required but not set")
        else:
            lines.append(f"  • {loc} ({env_hint}): {msg}")
    lines.append("Fix the values in .env or your environment and restart.")
    return "\n".join(lines)


def load_config() -> PipelineConfig:
    """Load and validate configuration. Raises :class:`ConfigError` on failure."""
    try:
        return PipelineConfig()
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


def load_config_or_exit() -> PipelineConfig:
    """Load config, print a clear error to stderr, and exit with code 1 on failure."""
    try:
        return load_config()
    except ConfigError as exc:
        print(exc, file=sys.stderr)  # noqa: T201
        raise SystemExit(1) from exc
