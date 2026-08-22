"""Minimal Flask dashboard for alert review and false-alarm feedback."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from flask import Flask, abort, redirect, render_template_string, request, send_file, url_for

from nannycam.types import PipelineEvent, SeverityTier

_INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Nannycam Alerts</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem; background: #0f1117; color: #e8eaed; }
    h1 { font-weight: 600; }
    .alert { display: flex; gap: 1rem; padding: 1rem; margin-bottom: 1rem;
             background: #1a1d27; border-radius: 8px; align-items: center; }
    .tier { font-weight: 700; padding: 0.25rem 0.6rem; border-radius: 4px; }
    .tier-1 { background: #3d5a20; color: #d4ed8a; }
    .tier-2 { background: #7a4f01; color: #ffd666; }
    .tier-3 { background: #7a1020; color: #ffb3b3; }
    .thumb { width: 120px; height: 68px; object-fit: cover; border-radius: 4px; background: #333; }
    a { color: #8ab4f8; }
    button { background: #333; color: #eee; border: 1px solid #555; padding: 0.4rem 0.8rem;
             border-radius: 4px; cursor: pointer; }
    button:hover { background: #444; }
  </style>
</head>
<body>
  <h1>Recent Alerts</h1>
  {% if not alerts %}
    <p>No alerts yet.</p>
  {% endif %}
  {% for a in alerts %}
  <div class="alert">
    {% if a.snapshot_path %}
      <img class="thumb" src="/snapshot/{{ a.event_id }}" alt="snapshot">
    {% else %}
      <div class="thumb"></div>
    {% endif %}
    <div style="flex:1">
      <span class="tier tier-{{ a.tier }}">Tier {{ a.tier }}</span>
      <strong>{{ a.source }}</strong> — {{ a.message }}<br>
      <small>{{ a.timestamp }} · <a href="/clip/{{ a.event_id }}">Play clip</a></small>
    </div>
    <form method="post" action="/feedback/{{ a.event_id }}">
      <button type="submit">False alarm</button>
    </form>
  </div>
  {% endfor %}
</body>
</html>
"""


class MonitoringDashboard:
    """Flask app for listing alerts, playing clips, and recording false-alarm feedback.

    Routes
    ------
    * ``GET /`` — recent alerts with thumbnails and tier badges.
    * ``GET /clip/<event_id>`` — stream saved MP4 clip.
    * ``GET /snapshot/<event_id>`` — serve alert thumbnail.
    * ``POST /feedback/<event_id>`` — mark alert as false alarm (SQLite).

    Example::

        dash = MonitoringDashboard(db_path="data/alerts.db", clips_dir="data/clips")
        dash.register(event)
        dash.run(host="0.0.0.0", port=8080)

    Args:
        db_path: SQLite database for alerts and feedback.
        clips_dir: Directory where :class:`~nannycam.capture.FrameGrabber` saves clips.
    """

    def __init__(self, db_path: str | Path = "data/alerts.db", clips_dir: str | Path = "data/clips") -> None:
        self.db_path = Path(db_path)
        self.clips_dir = Path(clips_dir)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.app = Flask(__name__)
        self._init_db()
        self._register_routes()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    event_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    tier INTEGER,
                    source TEXT,
                    message TEXT,
                    snapshot_path TEXT,
                    clip_path TEXT,
                    false_alarm INTEGER DEFAULT 0
                )
                """
            )

    def register(self, event: PipelineEvent) -> None:
        """Persist a scored event for dashboard display."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO alerts
                (event_id, timestamp, tier, source, message, snapshot_path, clip_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp,
                    event.tier.value,
                    event.source,
                    event.message,
                    event.snapshot_path,
                    event.clip_path,
                ),
            )

    def _register_routes(self) -> None:
        @self.app.route("/")
        def index() -> str:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE false_alarm = 0 ORDER BY timestamp DESC LIMIT 50"
                ).fetchall()
            return render_template_string(_INDEX_HTML, alerts=rows)

        @self.app.route("/clip/<event_id>")
        def clip(event_id: str):
            path = self._clip_path(event_id)
            if path is None:
                abort(404)
            return send_file(path, mimetype="video/mp4")

        @self.app.route("/snapshot/<event_id>")
        def snapshot(event_id: str):
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT snapshot_path FROM alerts WHERE event_id = ?", (event_id,)
                ).fetchone()
            if not row or not row[0]:
                abort(404)
            return send_file(row[0], mimetype="image/jpeg")

        @self.app.route("/feedback/<event_id>", methods=["POST"])
        def feedback(event_id: str):
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "UPDATE alerts SET false_alarm = 1 WHERE event_id = ?", (event_id,)
                )
            return redirect(url_for("index"))

    def _clip_path(self, event_id: str) -> Path | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT clip_path FROM alerts WHERE event_id = ?", (event_id,)
            ).fetchone()
        if not row or not row[0]:
            return None
        path = Path(row[0])
        return path if path.exists() else None

    def run(self, host: str = "0.0.0.0", port: int = 8080, **kwargs: object) -> None:
        """Start the Flask development server."""
        self.app.run(host=host, port=port, **kwargs)
