"""Alerts arrive, repeatedly, and a dead channel hurts nobody else."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

from nannycam.alerts import AlertDispatcher, DeliveryError, TelegramChannel, TelegramFeedback
from nannycam.store import AlertStore
from nannycam.types import PipelineEvent, SeverityTier

TOKEN = "123:SECRET"


class FakeServer:
    """A real HTTP server that behaves like Telegram and like a webhook."""

    def __init__(self):
        self.calls, self.fail, self.updates = [], [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                method = self.path.rsplit("/", 1)[-1]
                outer.calls.append((method, body, dict(self.headers)))
                rule = next((r for r in outer.fail if r[0] in (method, "*")), None)
                if rule:
                    code, reply = rule[1], rule[2]
                    if rule[3] is not None:
                        rule[3] -= 1
                        if rule[3] <= 0:
                            outer.fail.remove(rule)
                else:
                    code, reply = 200, {"ok": True, "result": {}}
                    if method == "getUpdates":
                        reply["result"], outer.updates = outer.updates, []
                data = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def break_method(self, method, code=500, times=None, **reply):
        self.fail.append([method, code, {"ok": False, **reply}, times])

    def sent(self, method):
        return [c for c in self.calls if c[0] == method]


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.server.shutdown()


def event(n=1, **kw):
    kw.setdefault("metadata", {"ask_feedback": True})
    return PipelineEvent(f"e{n}", 0.0, SeverityTier.TIER_1, "isolation", f"message {n}", **kw)


def dispatcher(server, **kw):
    kw.setdefault("retry_delays", (0.05,))
    return AlertDispatcher(TOKEN, "42", telegram_api_base=server.url, **kw)


def test_many_alerts_in_a_row_all_arrive(server):
    """The old sender reused a client across event loops, so later alerts could fail."""
    alerts = dispatcher(server)
    for n in range(5):
        alerts.dispatch(event(n))
        assert alerts.flush(5)
    assert len(server.sent("sendMessage")) == 5


def test_picture_and_button_are_attached(server, tmp_path):
    photo = tmp_path / "s.jpg"
    photo.write_bytes(b"\xff\xd8JPEGDATA")
    alerts = dispatcher(server)
    alerts.dispatch(event(snapshot_path=str(photo)))
    assert alerts.flush(5)
    body = server.sent("sendPhoto")[0][1]
    assert b"JPEGDATA" in body and b"False alarm" in body and b"message 1" in body


def test_a_rejected_picture_still_sends_the_words(server, tmp_path):
    photo = tmp_path / "s.jpg"
    photo.write_bytes(b"x")
    server.break_method("sendPhoto", 400, description="IMAGE_PROCESS_FAILED")
    alerts = dispatcher(server)
    alerts.dispatch(event(snapshot_path=str(photo)))
    assert alerts.flush(5) and server.sent("sendMessage")


def test_a_failure_is_retried_until_it_arrives(server):
    server.break_method("sendMessage", 502, times=3)
    alerts = dispatcher(server)
    alerts.dispatch(event())
    assert alerts.flush(5)
    assert len(server.sent("sendMessage")) == 4
    assert alerts.status["telegram"].healthy


def test_dispatch_returns_at_once_and_never_raises_when_everything_is_down():
    alerts = AlertDispatcher(TOKEN, "42", "http://127.0.0.1:9/hook",
                             telegram_api_base="http://127.0.0.1:9", retry_delays=(0.05,))
    began = time.monotonic()
    alerts.dispatch(event())
    assert time.monotonic() - began < 0.1
    assert not alerts.flush(0.5)
    assert set(alerts.status) == {"telegram", "webhook"}
    assert not any(s.healthy for s in alerts.status.values())


def test_one_dead_channel_does_not_delay_the_other(server):
    server.break_method("sendMessage", 500)
    alerts = dispatcher(server, webhook_url=f"{server.url}/hook", webhook_secret="s")
    alerts.dispatch(event())
    deadline = time.monotonic() + 3
    while not server.sent("hook") and time.monotonic() < deadline:
        time.sleep(0.01)
    _, body, headers = server.sent("hook")[0]
    assert json.loads(body)["message"] == "message 1"
    assert headers["X-Webhook-Secret"] == "s"


def test_webhook_error_status_is_a_failure(server):
    server.break_method("hook", 500, times=1)
    alerts = AlertDispatcher(webhook_url=f"{server.url}/hook", retry_delays=(0.05,))
    alerts.dispatch(event())
    assert alerts.flush(5) and len(server.sent("hook")) == 2


def test_unsent_alerts_survive_a_restart(server, tmp_path):
    store = AlertStore(tmp_path / "a.db")
    first = AlertDispatcher(TOKEN, "42", telegram_api_base="http://127.0.0.1:9", store=store)
    store.add(event())
    first.dispatch(event())
    first.close(timeout=0.3)
    assert store.recent()[0]["undelivered"]

    second = dispatcher(server, store=store)
    assert second.flush(5)
    assert b"message+1" in server.sent("sendMessage")[0][1]
    assert not store.recent()[0]["undelivered"]


def test_the_token_never_appears_in_an_error(server):
    channel = TelegramChannel(TOKEN, "42", "http://127.0.0.1:9")
    with pytest.raises(DeliveryError) as failure:
        channel.call("getMe")
    assert "SECRET" not in str(failure.value)


def press(event_id, chat=42, code="fa"):
    return {"update_id": 7, "callback_query": {
        "id": "q", "data": f"{code}:{event_id}",
        "message": {"message_id": 3, "chat": {"id": chat}}}}


def test_false_alarm_button_is_recorded(server, tmp_path):
    store = AlertStore(tmp_path / "a.db")
    store.add(event())
    feedback = TelegramFeedback(TelegramChannel(TOKEN, "42", server.url), store, poll_seconds=0)
    server.updates = [press("e1")]
    feedback.poll_once()
    assert store.get("e1")["feedback"] == "false_alarm"
    assert server.sent("answerCallbackQuery") and server.sent("editMessageReplyMarkup")
    feedback.poll_once()
    assert parse_qs(server.sent("getUpdates")[-1][1].decode())["offset"] == ["8"]


def test_a_button_press_from_another_chat_is_ignored(server, tmp_path):
    store = AlertStore(tmp_path / "a.db")
    store.add(event())
    server.updates = [press("e1", chat=666)]
    TelegramFeedback(TelegramChannel(TOKEN, "42", server.url), store, 0).poll_once()
    assert store.get("e1")["feedback"] is None


def test_an_old_database_is_upgraded(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "a.db")
    conn.execute("""CREATE TABLE alerts (event_id TEXT PRIMARY KEY, timestamp REAL,
        tier INTEGER, source TEXT, message TEXT, snapshot_path TEXT, clip_path TEXT,
        false_alarm INTEGER DEFAULT 0)""")
    conn.execute("INSERT INTO alerts VALUES ('old',1,1,'isolation','m',NULL,NULL,0)")
    conn.commit()
    conn.close()
    assert AlertStore(tmp_path / "a.db").recent()[0]["event_id"] == "old"


def test_old_alerts_and_their_pictures_are_deleted(tmp_path):
    store = AlertStore(tmp_path / "a.db")
    photo = tmp_path / "s.jpg"
    photo.write_bytes(b"x")
    store.add(event(snapshot_path=str(photo)))
    assert store.purge(30) == 0 and photo.exists()
    assert store.purge(0) == 1 and not photo.exists()
