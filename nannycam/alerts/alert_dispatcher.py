"""Send tiered alerts via Telegram and HTTP webhooks."""

from __future__ import annotations

import json
from typing import Any

import requests

from nannycam.types import PipelineEvent, SeverityTier


class AlertDispatcher:
    """Dispatch :class:`~nannycam.types.PipelineEvent` to Telegram and/or a webhook.

    Tier 0 events are logged locally only.  Tier 1+ events trigger outbound
    notifications when credentials are configured.

    Example::

        alerts = AlertDispatcher(
            telegram_token=os.environ["TELEGRAM_BOT_TOKEN"],
            telegram_chat_id=os.environ["TELEGRAM_CHAT_ID"],
            webhook_url=os.environ.get("WEBHOOK_URL"),
            dashboard_base_url="http://localhost:8080",
        )
        alerts.dispatch(event, snapshot_path="snap.jpg")

    Args:
        telegram_token: Bot token from BotFather (optional).
        telegram_chat_id: Target chat / group ID (optional).
        webhook_url: POST endpoint for JSON alert payloads (optional).
        webhook_secret: Sent as ``X-Webhook-Secret`` header when set.
        dashboard_base_url: Base URL embedded in Telegram messages for clip review.
    """

    def __init__(
        self,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        dashboard_base_url: str = "http://localhost:8080",
    ) -> None:
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.webhook_url = webhook_url
        self.webhook_secret = webhook_secret
        self.dashboard_base_url = dashboard_base_url.rstrip("/")
        self._bot = None

    def dispatch(
        self,
        event: PipelineEvent,
        *,
        snapshot_path: str | None = None,
    ) -> None:
        """Send notifications for ``event`` when tier ≥ 1.

        Args:
            event: Scored pipeline event from :class:`~nannycam.scorer.EventScorer`.
            snapshot_path: Optional JPEG/PNG to attach to the Telegram message.
        """
        if event.tier == SeverityTier.TIER_0:
            print(f"[TIER 0] {event.source}: {event.message}")  # noqa: T201
            return

        if self.telegram_token and self.telegram_chat_id:
            self._send_telegram(event, snapshot_path)

        if self.webhook_url:
            self._send_webhook(event)

    def _send_telegram(self, event: PipelineEvent, snapshot_path: str | None) -> None:
        """Post a message (and optional photo) via python-telegram-bot."""
        try:
            from telegram import Bot
        except ImportError:
            print("[alerts] python-telegram-bot not installed; skipping Telegram")  # noqa: T201
            return

        if self._bot is None:
            self._bot = Bot(token=self.telegram_token)

        text = (
            f"🚨 Tier {event.tier.value} — {event.source}\n"
            f"{event.message}\n"
            f"Time: {event.timestamp:.1f}s\n"
            f"Review: {self.dashboard_base_url}/"
        )

        # Sync helper — async bot API wrapped for scaffold simplicity
        import asyncio

        async def _post() -> None:
            assert self._bot is not None
            if snapshot_path:
                with open(snapshot_path, "rb") as photo:
                    await self._bot.send_photo(
                        chat_id=self.telegram_chat_id,
                        photo=photo,
                        caption=text,
                    )
            else:
                await self._bot.send_message(chat_id=self.telegram_chat_id, text=text)

        asyncio.run(_post())

    def _send_webhook(self, event: PipelineEvent) -> None:
        """POST JSON payload to the configured webhook URL."""
        payload: dict[str, Any] = {
            "event_id": event.event_id,
            "tier": event.tier.value,
            "source": event.source,
            "message": event.message,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }
        headers = {"Content-Type": "application/json"}
        if self.webhook_secret:
            headers["X-Webhook-Secret"] = self.webhook_secret

        try:
            requests.post(self.webhook_url, json=payload, headers=headers, timeout=10)
        except requests.RequestException as exc:
            print(f"[alerts] webhook failed: {exc}")  # noqa: T201
