"""Tests for the training kill switch (pure logic, no model / training run)."""

from __future__ import annotations

from pathlib import Path

from model_training import callbacks, config


class _StubTrainer:
    """Minimal stand-in for an Ultralytics trainer.

    The callback only ever touches ``save_dir`` and ``stop``; Ultralytics ORs
    ``stop`` into its own early-stopping flag and breaks the epoch loop
    immediately after firing ``on_fit_epoch_end``.
    """

    def __init__(self, save_dir: Path) -> None:
        self.save_dir = save_dir
        self.stop = False


def test_no_flags_leaves_training_running(tmp_path: Path) -> None:
    trainer = _StubTrainer(tmp_path)
    callbacks._on_fit_epoch_end(trainer)
    assert trainer.stop is False


def test_stop_flag_halts_training(tmp_path: Path) -> None:
    (tmp_path / config.FLAG_STOP).touch()
    trainer = _StubTrainer(tmp_path)

    callbacks._on_fit_epoch_end(trainer)

    assert trainer.stop is True


def test_stop_flag_is_consumed(tmp_path: Path) -> None:
    """A resume into the same directory must not stop again immediately."""
    (tmp_path / config.FLAG_STOP).touch()
    trainer = _StubTrainer(tmp_path)
    callbacks._on_fit_epoch_end(trainer)

    assert not (tmp_path / config.FLAG_STOP).exists()
    assert (tmp_path / f"{config.FLAG_STOP}.acknowledged").exists()

    resumed = _StubTrainer(tmp_path)
    callbacks._on_fit_epoch_end(resumed)
    assert resumed.stop is False


def test_logging_flag_toggles_writer_both_ways(tmp_path: Path) -> None:
    from ultralytics.utils.callbacks import tensorboard as tb

    sentinel = object()
    tb.WRITER = sentinel
    mute = callbacks._TensorBoardMute()

    mute.set_muted(True)
    assert tb.WRITER is None, "muting must detach the TensorBoard writer"

    mute.set_muted(False)
    assert tb.WRITER is sentinel, "unmuting must restore the original writer"


def test_muting_is_idempotent(tmp_path: Path) -> None:
    """Repeated epochs with the flag set must not lose the saved writer."""
    from ultralytics.utils.callbacks import tensorboard as tb

    sentinel = object()
    tb.WRITER = sentinel
    mute = callbacks._TensorBoardMute()

    mute.set_muted(True)
    mute.set_muted(True)
    mute.set_muted(False)

    assert tb.WRITER is sentinel
