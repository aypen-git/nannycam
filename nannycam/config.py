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
        # ``KEY=`` in .env means "not set", so a copied example file never turns
        # blanks into empty tokens or unparsable numbers.
        env_ignore_empty=True,
    )

    # -- what to watch -----------------------------------------------------
    video_source: str | None = Field(
        default=None, description="Camera index (0), stream URL (rtsp://...) or video file."
    )
    camera_name: str = Field(default="Nursery", description="Name used in alerts.")
    inference_device: str = Field(default="cpu", description="cpu, mps or cuda.")

    # -- who to tell -------------------------------------------------------
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    telegram_api_base: str = "https://api.telegram.org"
    webhook_url: str | None = None
    webhook_secret: str | None = None
    webhook_include_snapshot: bool = Field(
        default=False, description="Send the picture to the webhook as base64 JPEG."
    )
    heartbeat_url: str | None = Field(
        default=None,
        description="Fetched every minute while healthy, for an external dead-man's switch.",
    )

    # -- dashboard ---------------------------------------------------------
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = Field(default=8080, ge=1, le=65535)
    dashboard_password: str | None = None
    dashboard_base_url: str | None = Field(
        default=None, description="Address put in alerts. Unset leaves the link out."
    )
    data_dir: str = Field(default="data", description="Database, snapshots and secrets.")
    retention_days: float = Field(
        default=30.0, gt=0, description="Alerts and their pictures are deleted after this."
    )

    # -- camera faults -----------------------------------------------------
    camera_offline_seconds: float = Field(
        default=60.0, ge=5, le=3600, description="No picture for this long sends an alert."
    )

    # -- crying ------------------------------------------------------------
    audio_source: str = Field(
        default="off",
        description='"off", "camera" (sound from VIDEO_SOURCE), "mic" or "mic:<index>".',
    )
    cry_confidence: float = Field(default=0.3, gt=0, lt=1)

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

    # ------------------------------------------------------------------
    # Isolation v1 decision layer.
    #
    # Every value here is a reasoned default, not a fitted one, and the pilot
    # exists to replace them. They live in config rather than in code so that
    # tuning is a deployment change - the v1 architecture treats the whole set
    # as an output of the pilot rather than an assumption carried into it.
    #
    # isolation_tier1/tier2_minutes above are the user-facing controls and set
    # the ladder below; see _ladder_follows_minutes.
    # ------------------------------------------------------------------

    detect_fps: float = Field(
        default=5.0,
        gt=0,
        le=60,
        description=(
            "Detection rate. Not 3: IoU track association degrades as inter-frame "
            "motion grows, and the whole decision layer depends on stable tracks."
        ),
    )
    detector_confidence: float = Field(
        default=0.35,
        gt=0,
        lt=1,
        description=(
            "Detector threshold feeding the evidence estimator. Below the 0.5 used "
            "elsewhere on purpose: weak evidence is still evidence once aggregated, "
            "and discarding it per-frame is irreversible."
        ),
    )
    track_max_age_seconds: float = Field(
        default=2.0,
        gt=0,
        le=60,
        description=(
            "How long a track coasts unmatched before being dropped. Short by "
            "design: a stale track holds the isolation timer reset, so if an adult "
            "leaves while occluded it suppresses a real alert. A stale track is a "
            "missed alert (safety); a dropped track is a false alert (nuisance)."
        ),
    )
    adult_enter_window_seconds: float = Field(
        default=10.0,
        gt=0,
        le=600,
        description="Trailing window for declaring an adult has returned.",
    )
    adult_enter_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description=(
            "Fraction of frames in the enter window needing adult evidence. This is "
            "the transition an error turns into silence, so it is the strict one."
        ),
    )
    adult_exit_window_seconds: float = Field(
        default=20.0,
        gt=0,
        le=600,
        description="Trailing window for declaring the adult has gone.",
    )
    adult_exit_fraction: float = Field(
        default=0.9,
        gt=0,
        le=1,
        description=(
            "Fraction of frames in the exit window that must lack adult evidence. "
            "Between the two conditions the state simply holds - the hysteresis band."
        ),
    )
    isolation_decay_k: float = Field(
        default=6.0,
        ge=1,
        le=1000,
        description=(
            "How fast confirmed adult presence erases isolation credit, as a "
            "multiple of real time. At 6.0, ten seconds of adult presence erases "
            "sixty seconds of credit and a three-second transit erases eighteen - "
            "encoding the judgement that an adult walking past is not supervision."
        ),
    )
    child_absent_grace_seconds: float = Field(
        default=30.0,
        gt=0,
        le=3600,
        description="Child out of frame this long ends the episode and clears credit.",
    )
    ladder_possible_seconds: float = Field(
        default=37.5,
        gt=0,
        description="Credit at which an episode is worth retaining. Above the measured error floor.",
    )
    ladder_probable_seconds: float = Field(
        default=150.0,
        gt=0,
        description="Credit at which the retrospective verifier runs.",
    )
    ladder_confirmed_seconds: float = Field(
        default=300.0,
        gt=0,
        description=(
            "Credit at which a verified episode notifies. The single parameter the "
            "pilot most needs to settle; sweep 30/60/120/300/600 before trusting it."
        ),
    )
    ladder_escalated_seconds: float = Field(
        default=900.0,
        gt=0,
        description="Credit at which a confirmed episode escalates to a secondary contact.",
    )
    unknown_notify_seconds: float = Field(
        default=300.0,
        gt=0,
        description=(
            "Continuous UNKNOWN before telling the customer their camera cannot be "
            "read. Without this, UNKNOWN just relocates the silent failure."
        ),
    )
    buffer_seconds: float = Field(
        default=600.0,
        gt=0,
        description="Ring buffer length; supplies the +/-5 min clip and the verifier.",
    )

    @model_validator(mode="after")
    def _ladder_follows_minutes(self) -> PipelineConfig:
        """Derive the ladder from the two settings people actually change.

        ``ISOLATION_TIER1_MINUTES`` and ``ISOLATION_TIER2_MINUTES`` are the
        documented controls. The four ``LADDER_*`` rungs remain for tuning, and
        any that is set explicitly wins.
        """
        given = self.model_fields_set
        minutes_set = given & {"isolation_tier1_minutes", "isolation_tier2_minutes"}
        if minutes_set and self.isolation_tier2_minutes > self.isolation_tier1_minutes:
            confirmed = self.isolation_tier1_minutes * 60
            derived = {
                "ladder_confirmed_seconds": confirmed,
                "ladder_escalated_seconds": self.isolation_tier2_minutes * 60,
                # Same proportions as the defaults: verify at half way.
                "ladder_probable_seconds": confirmed * 0.5,
                "ladder_possible_seconds": confirmed * 0.125,
            }
            for name, value in derived.items():
                if name not in given:
                    object.__setattr__(self, name, value)
        return self

    @model_validator(mode="after")
    def _ladder_is_ordered(self) -> PipelineConfig:
        rungs = [
            ("ladder_possible_seconds", self.ladder_possible_seconds),
            ("ladder_probable_seconds", self.ladder_probable_seconds),
            ("ladder_confirmed_seconds", self.ladder_confirmed_seconds),
            ("ladder_escalated_seconds", self.ladder_escalated_seconds),
        ]
        for (lo_name, lo), (hi_name, hi) in zip(rungs, rungs[1:]):
            if hi <= lo:
                raise ValueError(
                    f"{hi_name} must be greater than {lo_name} "
                    f"(got {lo_name}={lo}, {hi_name}={hi})"
                )
        return self

    @model_validator(mode="after")
    def _hysteresis_band_exists(self) -> PipelineConfig:
        # The two fractions count opposite things: adult_enter_fraction is the
        # share of frames that must carry adult evidence to declare PRESENT,
        # adult_exit_fraction the share that must lack it to declare ABSENT.
        # Comparing them directly is meaningless. The band is the gap between
        # (1 - exit) and enter; without one, both conditions hold in the overlap
        # and the state is decided by evaluation order rather than by evidence.
        tolerated = 1.0 - self.adult_exit_fraction
        if tolerated >= self.adult_enter_fraction:
            raise ValueError(
                "no hysteresis band between the adult-present and adult-absent "
                f"conditions: declaring PRESENT needs evidence in "
                f"{self.adult_enter_fraction:.0%} of frames, but declaring ABSENT "
                f"tolerates it in {tolerated:.0%}. Require "
                "(1 - adult_exit_fraction) < adult_enter_fraction."
            )
        return self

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
