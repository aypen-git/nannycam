"""The outside world: Telegram and webhooks, over plain HTTP.

A channel either delivers or raises :class:`DeliveryError`. It never decides that
a failure is acceptable - that belongs to the outbox, which retries.

Telegram is called directly rather than through python-telegram-bot. That library
is asyncio-based, and the previous code started a new event loop for every alert
while reusing one client bound to the first, now closed, loop.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests

from nannycam.types import PipelineEvent

TIMEOUT = (5, 20)
CAPTION_LIMIT = 1024


class DeliveryError(Exception):
    """A message was not delivered. ``retry_after`` is the server's own request."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def feedback_keyboard(event_id: str) -> dict[str, Any]:
    return {
        "inline_keyboard": [[
            {"text": "False alarm", "callback_data": f"fa:{event_id}"},
            {"text": "It was real", "callback_data": f"ok:{event_id}"},
        ]]
    }


class TelegramChannel:
    name = "telegram"

    def __init__(self, token: str, chat_id: str, api_base: str = "https://api.telegram.org"):
        self._token = token
        self.chat_id = str(chat_id)
        self._base = f"{api_base.rstrip('/')}/bot{token}"

    def call(self, method: str, http_timeout=TIMEOUT, files=None, **fields: Any) -> Any:
        try:
            response = requests.post(
                f"{self._base}/{method}", data=fields, files=files, timeout=http_timeout
            )
        except requests.RequestException as exc:
            # The exception text contains the URL, and the URL contains the token.
            raise DeliveryError(f"Telegram unreachable ({type(exc).__name__})") from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.ok and body.get("ok"):
            return body.get("result")
        detail = str(body.get("description") or f"HTTP {response.status_code}")
        retry = (body.get("parameters") or {}).get("retry_after")
        raise DeliveryError(f"Telegram refused: {detail}".replace(self._token, "***"), retry)

    def send(self, event: PipelineEvent, text: str) -> None:
        fields: dict[str, Any] = {"chat_id": self.chat_id}
        if event.metadata.get("ask_feedback"):
            fields["reply_markup"] = json.dumps(feedback_keyboard(event.event_id))

        photo = _read(event.snapshot_path)
        if photo is not None:
            try:
                self.call("sendPhoto", files={"photo": ("snapshot.jpg", photo, "image/jpeg")},
                          caption=text[:CAPTION_LIMIT], **fields)
                return
            except DeliveryError as exc:
                # A picture problem must not cost the message. Rate limits and an
                # unreachable server would fail the text too, so let those retry.
                if exc.retry_after or "unreachable" in str(exc):
                    raise
        self.call("sendMessage", text=text, **fields)


class WebhookChannel:
    name = "webhook"

    def __init__(self, url: str, secret: str | None = None, include_snapshot: bool = False):
        self.url = url
        self.secret = secret
        self.include_snapshot = include_snapshot

    def send(self, event: PipelineEvent, text: str) -> None:
        payload: dict[str, Any] = {
            "event_id": event.event_id,
            "tier": int(event.tier),
            "source": event.source,
            "message": event.message,
            "text": text,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }
        if self.include_snapshot:
            photo = _read(event.snapshot_path)
            if photo is not None:
                payload["snapshot_jpeg_base64"] = base64.b64encode(photo).decode()
        headers = {"X-Webhook-Secret": self.secret} if self.secret else {}
        try:
            response = requests.post(self.url, json=payload, headers=headers, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise DeliveryError(f"Webhook unreachable ({type(exc).__name__})") from None
        if not response.ok:
            raise DeliveryError(f"Webhook answered HTTP {response.status_code}")


def _read(path: str | None) -> bytes | None:
    if not path:
        return None
    try:
        return Path(path).read_bytes()
    except OSError:
        return None
