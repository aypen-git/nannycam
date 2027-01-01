"""Hear the "False alarm" button that is attached to Telegram alerts.

Long-polls Telegram, so nothing on the home network has to be reachable from
outside. Presses from any chat other than the configured one are ignored.
"""

from __future__ import annotations

import json
import logging
import threading

from nannycam.alerts.channels import DeliveryError, TelegramChannel
from nannycam.store import AlertStore

logger = logging.getLogger(__name__)

_VERDICTS = {"fa": ("false_alarm", "Marked as a false alarm"), "ok": ("real", "Marked as real")}


class TelegramFeedback:
    def __init__(self, channel: TelegramChannel, store: AlertStore, poll_seconds: int = 25):
        self.channel = channel
        self.store = store
        self.poll_seconds = poll_seconds
        self._offset = 0
        self._stop = threading.Event()

    def start(self) -> TelegramFeedback:
        threading.Thread(target=self._run, name="telegram-feedback", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        backoff = 5.0
        while not self._stop.is_set():
            try:
                self.poll_once()
                backoff = 5.0
            except DeliveryError as exc:
                logger.warning("Cannot read Telegram button presses: %s", exc)
                self._stop.wait(exc.retry_after or backoff)
                backoff = min(300.0, backoff * 2)
            except Exception:  # noqa: BLE001 - buttons failing must not end the thread
                logger.exception("Telegram button handling failed")
                self._stop.wait(backoff)

    def poll_once(self) -> int:
        updates = self.channel.call(
            "getUpdates", http_timeout=(5, self.poll_seconds + 10), timeout=self.poll_seconds,
            offset=self._offset, allowed_updates=json.dumps(["callback_query"]),
        )
        for update in updates or []:
            self._offset = max(self._offset, update["update_id"] + 1)
            if "callback_query" in update:
                self._handle(update["callback_query"])
        return len(updates or [])

    def _handle(self, query: dict) -> None:
        message = query.get("message") or {}
        chat = str((message.get("chat") or {}).get("id", ""))
        code, _, event_id = str(query.get("data", "")).partition(":")
        if chat != self.channel.chat_id or code not in _VERDICTS:
            logger.warning("Ignored a button press from an unexpected chat")
            return
        verdict, reply = _VERDICTS[code]
        if not self.store.set_feedback(event_id, verdict):
            reply = "That alert is no longer stored"
        self.channel.call("answerCallbackQuery", callback_query_id=query["id"], text=reply)
        self.channel.call(
            "editMessageReplyMarkup", chat_id=chat, message_id=message.get("message_id"),
            reply_markup=json.dumps({"inline_keyboard": [[
                {"text": f"✓ {reply}", "callback_data": f"{code}:{event_id}"}
            ]]}),
        )
