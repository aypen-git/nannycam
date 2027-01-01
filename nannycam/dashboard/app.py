"""The dashboard: is it working, what happened, was it real.

Everything except the login page and ``/healthz`` needs the password. It listens on
this computer only unless told otherwise.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from nannycam.store import AlertStore
from nannycam.types import PipelineEvent

MAX_FAILURES, FAILURE_WINDOW = 10, 300.0


def load_secrets(data_dir: str | Path, password: str | None = None) -> tuple[str, str, bool]:
    """``(password, session key, generated)``; both are created on first use."""
    path = Path(data_dir) / "dashboard_secrets.json"
    saved = json.loads(path.read_text()) if path.is_file() else {}
    before = dict(saved)
    saved.setdefault("session_key", secrets.token_hex(32))
    if not password:
        saved.setdefault("password", secrets.token_urlsafe(9))
    if saved != before:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(saved, handle)
    return password or saved["password"], saved["session_key"], not password


class MonitoringDashboard:
    """Flask app over an :class:`~nannycam.store.AlertStore`.

    Args:
        store: Where alerts live.
        password: Required. There is no unprotected mode.
        session_key: Signs the login cookie.
        monitor: Running :class:`~nannycam.monitor.Monitor`, for live status.
    """

    def __init__(self, store: AlertStore, password: str, session_key: str, monitor=None) -> None:
        if not password:
            raise ValueError("the dashboard needs a password")
        self.store = store
        self.monitor = monitor
        self._password = password
        # In the cookie, so changing the password signs everybody out.
        self._proof = hmac.new(session_key.encode(), password.encode(), hashlib.sha256).hexdigest()
        self._failures: dict[str, deque[float]] = defaultdict(deque)

        self.app = Flask(__name__)
        self.app.secret_key = session_key
        self.app.config.update(
            SESSION_COOKIE_HTTPONLY=True,
            SESSION_COOKIE_SAMESITE="Lax",
            SESSION_COOKIE_NAME="nannycam",
            PERMANENT_SESSION_LIFETIME=timedelta(days=30),
            MAX_CONTENT_LENGTH=64 * 1024,
        )
        self._register_routes()

    def register(self, event: PipelineEvent) -> None:
        self.store.add(event)

    def _signed_in(self) -> bool:
        return hmac.compare_digest(str(session.get("proof", "")), self._proof)

    def _locked_out(self, address: str) -> bool:
        recent = self._failures[address]
        while recent and recent[0] < time.monotonic() - FAILURE_WINDOW:
            recent.popleft()
        return len(recent) >= MAX_FAILURES

    def _register_routes(self) -> None:
        app = self.app

        @app.before_request
        def guard():
            if request.endpoint in ("login", "healthz", "static"):
                return None
            if not self._signed_in():
                if request.path.startswith("/api/"):
                    abort(401)
                return redirect(url_for("login"))
            if request.method == "POST" and not hmac.compare_digest(
                request.form.get("csrf", ""), str(session.get("csrf", "-"))
            ):
                abort(400)
            return None

        @app.after_request
        def headers(response: Response) -> Response:
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; frame-ancestors 'none'; form-action 'self'"
            )
            return response

        @app.route("/healthz")
        def healthz():
            ok = self.monitor is None or self.monitor.alive()
            return jsonify(ok=ok), 200 if ok else 503

        @app.route("/login", methods=["GET", "POST"])
        def login():
            error, code = "", 200
            if request.method == "POST":
                address = request.remote_addr or "?"
                if self._locked_out(address):
                    error, code = "Too many tries. Wait five minutes.", 429
                elif hmac.compare_digest(
                    request.form.get("password", "").encode(), self._password.encode()
                ):
                    session.clear()
                    session.permanent = True
                    session["proof"] = self._proof
                    session["csrf"] = secrets.token_hex(16)
                    return redirect(url_for("index"))
                else:
                    self._failures[address].append(time.monotonic())
                    error, code = "That password is not right.", 401
            return render_template("login.html", error=error), code

        @app.route("/logout", methods=["POST"])
        def logout():
            session.clear()
            return redirect(url_for("login"))

        @app.route("/")
        def index():
            return render_template(
                "index.html", alerts=self.store.recent(), csrf=session["csrf"],
                status=self.monitor.status() if self.monitor else None, clock=_clock,
            )

        @app.route("/api/status")
        def status():
            latest = self.store.recent(1)
            return jsonify(
                status=self.monitor.status() if self.monitor else None,
                latest=latest[0]["event_id"] if latest else None,
            )

        @app.route("/live.jpg")
        def live():
            jpeg = self.monitor.picture() if self.monitor else None
            return Response(jpeg, mimetype="image/jpeg") if jpeg else abort(404)

        @app.route("/snapshot/<event_id>")
        def snapshot(event_id: str):
            alert = self.store.get(event_id)
            path = Path(alert["snapshot_path"]) if alert and alert["snapshot_path"] else None
            if path is None or not path.is_file():
                abort(404)
            return send_file(path.resolve(), mimetype="image/jpeg")

        @app.route("/feedback/<event_id>", methods=["POST"])
        def feedback(event_id: str):
            verdict = request.form.get("verdict") or None
            if verdict not in (None, "false_alarm", "real"):
                abort(400)
            if not self.store.set_feedback(event_id, verdict):
                abort(404)
            return redirect(url_for("index"))

    def run(self, host: str = "127.0.0.1", port: int = 8080) -> None:
        """Serve until the process ends."""
        from waitress import serve

        serve(self.app, host=host, port=port, threads=6, ident="nannycam")


def _clock(epoch: float | None) -> str:
    return time.strftime("%a %d %b, %H:%M", time.localtime(epoch)) if epoch else ""
