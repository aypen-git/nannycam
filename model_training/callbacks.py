"""Mid-run kill switch for Ultralytics training.

Two flag files, polled once per epoch inside the active run directory::

    touch model_training/runs/child_adult/LOGGING_OFF   # mute TensorBoard writes
    rm    model_training/runs/child_adult/LOGGING_OFF   # resume them
    touch model_training/runs/child_adult/STOP          # finish epoch, save, exit

``results.csv`` is never muted. It is the permanent record of the run and costs
kilobytes and microseconds per epoch; muting it would also destroy the loss
curves that ``evaluate.py`` needs to diagnose over/underfitting.

The hook runs on ``on_fit_epoch_end``, which Ultralytics fires immediately
before its ``if self.stop: break`` and after the epoch's checkpoint save, so a
STOP takes effect on the current epoch without losing work.
"""

from __future__ import annotations

import logging
from pathlib import Path

from model_training import config

logger = logging.getLogger(__name__)


class _TensorBoardMute:
    """Toggle Ultralytics' TensorBoard writer without restarting training.

    Ultralytics holds a single module-level ``WRITER``; swapping it for ``None``
    makes its logging callbacks no-op, and restoring the saved reference brings
    them back. Wrapped in try/except because the TensorBoard integration is
    optional and absent installs must not break training.
    """

    def __init__(self) -> None:
        self._saved = None
        self._muted = False

    def set_muted(self, muted: bool) -> None:
        if muted == self._muted:
            return
        try:
            from ultralytics.utils.callbacks import tensorboard as tb
        except Exception:  # pragma: no cover - optional dependency
            return

        if muted:
            self._saved = getattr(tb, "WRITER", None)
            tb.WRITER = None
            self._muted = True
            logger.warning("kill switch: TensorBoard logging MUTED (results.csv unaffected)")
        else:
            tb.WRITER = self._saved
            self._muted = False
            logger.warning("kill switch: TensorBoard logging RESUMED")


_tb_mute = _TensorBoardMute()


def _on_fit_epoch_end(trainer) -> None:
    run_dir = Path(trainer.save_dir)

    _tb_mute.set_muted((run_dir / config.FLAG_LOGGING_OFF).exists())

    stop_flag = run_dir / config.FLAG_STOP
    if stop_flag.exists() and not trainer.stop:
        trainer.stop = True
        logger.warning("kill switch: STOP flag seen - finishing this epoch, then exiting cleanly")
        # Consume the flag so a later resume into the same directory does not
        # immediately stop again.
        try:
            stop_flag.rename(run_dir / f"{config.FLAG_STOP}.acknowledged")
        except OSError:
            pass


def register(model) -> None:
    """Attach the kill switch to a YOLO model before calling ``.train()``."""
    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
