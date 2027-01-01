"""Deliver alerts without ever holding up, or bringing down, the monitor.

``dispatch`` queues and returns. A worker thread per channel does the sending and
keeps retrying with growing gaps until it succeeds or the message is too old to
be useful. One channel failing never delays another.

Unsent messages are written to the store, so an alert raised while the internet
was down survives a restart.
"""

from __future__ import annotations

import heapq
import itertools
import json
import logging
import threading
import time
from dataclasses import dataclass

from nannycam.alerts.channels import DeliveryError, TelegramChannel, WebhookChannel
from nannycam.store import AlertStore
from nannycam.types import PipelineEvent, SeverityTier

logger = logging.getLogger(__name__)

RETRY_DELAYS = (2, 5, 15, 30, 60, 120, 300)
GIVE_UP_AFTER_SECONDS = 12 * 3600


@dataclass
class ChannelStatus:
    last_ok_at: float | None = None
    last_error: str = ""
    last_error_at: float | None = None
    waiting: int = 0

    @property
    def healthy(self) -> bool:
        if self.last_error_at is None:
            return True
        return self.last_ok_at is not None and self.last_ok_at >= self.last_error_at


class AlertDispatcher:
    """Queue alerts for every configured channel.

    Example::

        alerts = AlertDispatcher(telegram_token=..., telegram_chat_id=...)
        alerts.dispatch(event)      # returns immediately, never raises
        alerts.close(timeout=5)     # give waiting messages a last chance

    Args:
        telegram_token / telegram_chat_id: Both are needed to enable Telegram.
        webhook_url: JSON is POSTed here.
        dashboard_base_url: Added to messages as a link when set.
        store: Remembers unsent messages across restarts.
        channels: Replaces the channels built from the arguments above.
    """

    def __init__(
        self,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        dashboard_base_url: str | None = None,
        *,
        telegram_api_base: str = "https://api.telegram.org",
        webhook_include_snapshot: bool = False,
        store: AlertStore | None = None,
        channels: list | None = None,
        retry_delays: tuple[float, ...] = RETRY_DELAYS,
        give_up_after: float = GIVE_UP_AFTER_SECONDS,
    ) -> None:
        if channels is None:
            channels = []
            if telegram_token and telegram_chat_id:
                channels.append(TelegramChannel(telegram_token, telegram_chat_id,
                                                telegram_api_base))
            if webhook_url:
                channels.append(WebhookChannel(webhook_url, webhook_secret,
                                               webhook_include_snapshot))
        self.dashboard_base_url = dashboard_base_url.rstrip("/") if dashboard_base_url else None
        self.store = store
        self._workers = {
            c.name: _ChannelWorker(c, store, retry_delays, give_up_after) for c in channels
        }
        self._resume()

    @property
    def configured(self) -> bool:
        return bool(self._workers)

    @property
    def status(self) -> dict[str, ChannelStatus]:
        return {name: worker.status for name, worker in self._workers.items()}

    def channel(self, name: str):
        worker = self._workers.get(name)
        return worker.channel if worker else None

    def dispatch(self, event: PipelineEvent, *, snapshot_path: str | None = None) -> None:
        """Queue ``event`` for delivery. Tier 0 is logged only."""
        if snapshot_path:
            event.snapshot_path = snapshot_path
        if event.tier == SeverityTier.TIER_0:
            logger.info("[tier 0] %s: %s", event.source, event.message)
            return
        if not self._workers:
            logger.warning("No alert channel is set up. Not sent: %s", event.message)
            return
        text = self.format(event)
        for worker in self._workers.values():
            worker.put(event, text)

    def format(self, event: PipelineEvent) -> str:
        lines = [event.message]
        clock = event.metadata.get("local_time")
        if clock:
            lines.append(f"Time: {clock}")
        if self.dashboard_base_url:
            lines.append(f"Review: {self.dashboard_base_url}/")
        return "\n".join(lines)

    def flush(self, timeout: float) -> bool:
        """Wait up to ``timeout`` for the queues to empty. True when they did."""
        deadline = time.monotonic() + timeout
        while any(w.status.waiting for w in self._workers.values()):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def close(self, timeout: float = 5.0) -> None:
        self.flush(timeout)
        for worker in self._workers.values():
            worker.stop()

    def _resume(self) -> None:
        if self.store is None:
            return
        try:
            rows = self.store.pending_deliveries()
        except Exception:  # noqa: BLE001 - a damaged store must not stop monitoring
            logger.exception("Could not read unsent alerts from the last run")
            return
        for row in rows:
            worker = self._workers.get(row["channel"])
            if worker is None:
                continue
            event = PipelineEvent(
                event_id=row["event_id"], timestamp=row["timestamp"],
                tier=SeverityTier(row["tier"]), source=row["source"],
                message=row["message"], snapshot_path=row["snapshot_path"],
                clip_path=row["clip_path"], metadata=json.loads(row["metadata"] or "{}"),
            )
            worker.put(event, self.format(event), queued_at=row["created_at"])


class _ChannelWorker:
    """One thread, one channel, a queue ordered by when to try next."""

    def __init__(self, channel, store, retry_delays, give_up_after) -> None:
        self.channel = channel
        self.status = ChannelStatus()
        self._store = store
        self._delays = retry_delays
        self._give_up_after = give_up_after
        self._heap: list = []
        self._order = itertools.count()
        self._cond = threading.Condition()
        self._stopped = False
        threading.Thread(target=self._run, name=f"alerts-{channel.name}", daemon=True).start()

    def put(self, event: PipelineEvent, text: str, queued_at: float | None = None) -> None:
        self._record(event, "pending", 0)
        with self._cond:
            heapq.heappush(self._heap, (time.monotonic(), next(self._order), 0,
                                        queued_at or time.time(), event, text))
            self.status.waiting += 1
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stopped and (
                    not self._heap or self._heap[0][0] > time.monotonic()
                ):
                    wait = self._heap[0][0] - time.monotonic() if self._heap else None
                    self._cond.wait(wait)
                if self._stopped:
                    return
                _, order, attempts, queued_at, event, text = heapq.heappop(self._heap)
            self._attempt(order, attempts, queued_at, event, text)

    def _attempt(self, order, attempts, queued_at, event, text) -> None:
        attempts += 1
        try:
            self.channel.send(event, text)
        except Exception as exc:  # noqa: BLE001 - nothing may kill this thread
            error = str(exc) if isinstance(exc, DeliveryError) else type(exc).__name__
            self.status.last_error = error
            self.status.last_error_at = time.time()
            if time.time() - queued_at > self._give_up_after:
                logger.error("Gave up on %s after %d tries: %s", self.channel.name, attempts, error)
                self._record(event, "failed", attempts, error)
                with self._cond:
                    self.status.waiting -= 1
                return
            delay = getattr(exc, "retry_after", None) or self._delays[
                min(attempts - 1, len(self._delays) - 1)
            ]
            logger.warning("%s failed (%s); retrying in %.0fs", self.channel.name, error, delay)
            self._record(event, "pending", attempts, error)
            with self._cond:
                heapq.heappush(self._heap, (time.monotonic() + delay, order, attempts,
                                            queued_at, event, text))
            return
        self.status.last_ok_at = time.time()
        self._record(event, "sent", attempts)
        with self._cond:
            self.status.waiting -= 1

    def _record(self, event, status, attempts, error="") -> None:
        if self._store is None:
            return
        try:
            self._store.record_delivery(event.event_id, self.channel.name, status, attempts, error)
        except Exception:  # noqa: BLE001 - the message matters more than the record of it
            logger.exception("Could not record delivery state")
