"""Tests for central pipeline configuration."""

import pytest
from pydantic import ValidationError

from nannycam.config import ConfigError, PipelineConfig, load_config


def test_defaults_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "ISOLATION_TIER1_MINUTES",
        "ISOLATION_TIER2_MINUTES",
        "CRY_GAP_SECONDS",
        "CRY_ACCUMULATION_THRESHOLD_SECONDS",
        "IMPACT_PROXIMITY_RADIUS_PX",
        "IMPACT_VELOCITY_THRESHOLD",
        "IMPACT_RECOIL_WINDOW_FRAMES",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = PipelineConfig(_env_file=None)
    assert cfg.isolation_tier1_minutes == 5.0
    assert cfg.isolation_tier2_minutes == 15.0
    assert cfg.cry_gap_seconds == 10.0
    assert cfg.cry_accumulation_threshold_seconds == 30.0
    assert cfg.impact_proximity_radius_px == 80.0
    assert cfg.impact_velocity_threshold == 120.0
    assert cfg.impact_recoil_window_frames == 10


def test_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISOLATION_TIER1_MINUTES", "3")
    monkeypatch.setenv("ISOLATION_TIER2_MINUTES", "10")
    monkeypatch.setenv("CRY_GAP_SECONDS", "8")
    monkeypatch.setenv("CRY_ACCUMULATION_THRESHOLD_SECONDS", "45")
    monkeypatch.setenv("IMPACT_PROXIMITY_RADIUS_PX", "100")
    monkeypatch.setenv("IMPACT_VELOCITY_THRESHOLD", "150")
    monkeypatch.setenv("IMPACT_RECOIL_WINDOW_FRAMES", "12")

    cfg = PipelineConfig(_env_file=None)
    assert cfg.isolation_tier1_minutes == 3.0
    assert cfg.isolation_tier2_minutes == 10.0
    assert cfg.cry_gap_seconds == 8.0
    assert cfg.cry_accumulation_threshold_seconds == 45.0
    assert cfg.impact_proximity_radius_px == 100.0
    assert cfg.impact_velocity_threshold == 150.0
    assert cfg.impact_recoil_window_frames == 12


def test_tier2_must_exceed_tier1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISOLATION_TIER1_MINUTES", "15")
    monkeypatch.setenv("ISOLATION_TIER2_MINUTES", "10")

    with pytest.raises(ValidationError, match="isolation_tier2_minutes must be greater"):
        PipelineConfig(_env_file=None)


def test_rejects_non_numeric_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRY_GAP_SECONDS", "not-a-number")

    with pytest.raises(ValidationError):
        PipelineConfig(_env_file=None)


def test_rejects_out_of_range_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPACT_RECOIL_WINDOW_FRAMES", "0")

    with pytest.raises(ValidationError):
        PipelineConfig(_env_file=None)


def test_load_config_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISOLATION_TIER1_MINUTES", "20")
    monkeypatch.setenv("ISOLATION_TIER2_MINUTES", "5")

    with pytest.raises(ConfigError, match="Pipeline configuration is invalid"):
        load_config()


def test_yolo_model_path_defaults_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YOLO_MODEL_PATH", raising=False)
    cfg = PipelineConfig(_env_file=None)
    assert cfg.yolo_model_path is None


def test_yolo_model_path_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLO_MODEL_PATH", "models/baby_detector.pt")
    cfg = PipelineConfig(_env_file=None)
    assert cfg.yolo_model_path == "models/baby_detector.pt"
