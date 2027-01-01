"""Nothing about a child is visible without the password."""

from __future__ import annotations

import re

import pytest

from nannycam.config import PipelineConfig
from nannycam.dashboard import MonitoringDashboard, load_secrets
from nannycam.store import AlertStore
from nannycam.types import PipelineEvent, SeverityTier


@pytest.fixture
def client(tmp_path):
    photo = tmp_path / "s.jpg"
    photo.write_bytes(b"\xff\xd8photo")
    store = AlertStore(tmp_path / "a.db")
    store.add(PipelineEvent("e1", 0, SeverityTier.TIER_1, "isolation", "<b>alone</b>",
                            snapshot_path=str(photo)))
    client = MonitoringDashboard(store, "right", "key").app.test_client()
    client.store = store
    return client


def sign_in(client):
    assert client.post("/login", data={"password": "right"}).status_code == 302
    return re.search(r'name="csrf" value="(\w+)"', client.get("/").text).group(1)


@pytest.mark.parametrize("path", ["/", "/live.jpg", "/snapshot/e1", "/api/status"])
def test_everything_needs_the_password(client, path):
    response = client.get(path)
    assert response.status_code in (302, 401)
    assert b"alone" not in response.data and b"photo" not in response.data


def test_feedback_needs_the_password(client):
    client.post("/feedback/e1", data={"verdict": "false_alarm"})
    assert client.store.get("e1")["feedback"] is None


def test_signing_in_shows_alerts_and_pictures(client):
    sign_in(client)
    page = client.get("/").text
    assert "&lt;b&gt;alone" in page and "<b>alone" not in page
    assert client.get("/snapshot/e1").data == b"\xff\xd8photo"


def test_false_alarm_and_undo(client):
    token = sign_in(client)
    client.post("/feedback/e1", data={"verdict": "false_alarm", "csrf": token})
    assert client.store.get("e1")["feedback"] == "false_alarm"
    assert "Undo" in client.get("/").text
    client.post("/feedback/e1", data={"verdict": "", "csrf": token})
    assert client.store.get("e1")["feedback"] is None


def test_other_sites_cannot_press_the_button(client):
    sign_in(client)
    assert client.post("/feedback/e1", data={"verdict": "false_alarm"}).status_code == 400
    assert client.store.get("e1")["feedback"] is None


def test_guessing_is_stopped(client):
    codes = [client.post("/login", data={"password": "no"}).status_code for _ in range(11)]
    assert codes[0] == 401 and codes[-1] == 429
    assert client.post("/login", data={"password": "right"}).status_code == 429


def test_health_check_is_open_and_says_nothing(client):
    assert client.get("/healthz").get_json() == {"ok": True}


def test_there_is_no_unprotected_mode(tmp_path):
    with pytest.raises(ValueError):
        MonitoringDashboard(AlertStore(tmp_path / "x.db"), "", "key")


def test_a_password_is_made_and_kept(tmp_path):
    first = load_secrets(tmp_path)
    assert first[2] and len(first[0]) >= 12 and load_secrets(tmp_path) == first
    assert (tmp_path / "dashboard_secrets.json").stat().st_mode & 0o077 == 0
    assert load_secrets(tmp_path, "mine")[0] == "mine"


def test_it_listens_on_this_computer_only_by_default():
    assert PipelineConfig(_env_file=None).dashboard_host == "127.0.0.1"
