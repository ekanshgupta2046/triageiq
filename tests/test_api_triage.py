from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from triageiq.api import main
from triageiq.api.main import app, get_session


RESULT = {
    "queue": "IT Support",
    "queue_confidence": 0.41,
    "queue_auto": False,
    "type": "Incident",
    "type_confidence": 0.82,
    "type_auto": True,
    "priority": "high",
    "priority_confidence": 0.55,
    "priority_note": "suggestion only, a human confirms priority",
    "needs_human": True,
    "suggested_articles": [],
}


def test_triage_returns_the_saved_record_id(monkeypatch):
    monkeypatch.setattr(main, "triage_ticket", lambda text: dict(RESULT))
    monkeypatch.setattr(main, "save_ticket", lambda session, text, result: SimpleNamespace(id=7))
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: None)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.status_code == 200
    assert response.json()["record_id"] == 7


def test_triage_still_answers_when_the_database_is_down(monkeypatch, caplog):
    engine = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/x", connect_args={"connect_timeout": 3})

    def down_session():
        with Session(engine) as session:
            yield session

    monkeypatch.setattr(main, "triage_ticket", lambda text: dict(RESULT))
    monkeypatch.setitem(app.dependency_overrides, get_session, down_session)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.status_code == 200
    assert response.json()["record_id"] is None
    assert response.json()["queue"] == "IT Support"
    assert "could not save" in caplog.text