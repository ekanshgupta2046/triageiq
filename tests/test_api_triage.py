from contextlib import contextmanager
from types import SimpleNamespace
from uuid import UUID

import psycopg
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from triageiq.api import main
from triageiq.api.main import app, get_session
from triageiq.workflow import graph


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

ARTICLE = graph.ARTICLES[0]
WAITING = dict(RESULT, suggested_articles=[{"id": ARTICLE["id"], "title": ARTICLE["title"], "distance": 0.2}])


def use_memory_workflow(monkeypatch, result):
    workflow = graph.build_graph(InMemorySaver())

    @contextmanager
    def open_workflow():
        yield workflow

    monkeypatch.setattr(graph, "triage_ticket", lambda text: dict(result))
    monkeypatch.setattr(main, "open_workflow", open_workflow)
    return workflow


def use_fake_save(monkeypatch):
    saved = {}

    def save_ticket(session, text, result, thread_id=None):
        saved["thread_id"] = thread_id
        return SimpleNamespace(id=7)

    monkeypatch.setattr(main, "save_ticket", save_ticket)
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: None)
    return saved


def test_triage_pauses_for_approval_and_saves_the_thread_id(monkeypatch):
    workflow = use_memory_workflow(monkeypatch, WAITING)
    saved = use_fake_save(monkeypatch)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.status_code == 200
    assert response.json()["record_id"] == 7
    assert response.json()["status"] == "waiting_for_approval"
    assert ARTICLE["title"] in response.json()["proposed_resolution"]
    assert isinstance(saved["thread_id"], UUID)
    config = {"configurable": {"thread_id": str(saved["thread_id"])}}
    assert workflow.get_state(config).next == ("approval",)


def test_triage_reports_an_escalated_ticket(monkeypatch):
    use_memory_workflow(monkeypatch, RESULT)
    use_fake_save(monkeypatch)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.json()["status"] == "escalated"
    assert "no close knowledge base article" in response.json()["reason"]


def test_triage_still_answers_when_the_workflow_cannot_run(monkeypatch, caplog):
    @contextmanager
    def broken_workflow():
        raise psycopg.OperationalError("down")
        yield

    saved = use_fake_save(monkeypatch)
    monkeypatch.setattr(main, "triage_ticket", lambda text: dict(RESULT))
    monkeypatch.setattr(main, "open_workflow", broken_workflow)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.status_code == 200
    assert response.json()["status"] is None
    assert saved["thread_id"] is None
    assert "could not run the workflow" in caplog.text


def test_triage_still_answers_when_the_database_is_down(monkeypatch, caplog):
    engine = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/x", connect_args={"connect_timeout": 3})

    def down_session():
        with Session(engine) as session:
            yield session

    use_memory_workflow(monkeypatch, WAITING)
    monkeypatch.setitem(app.dependency_overrides, get_session, down_session)

    response = TestClient(app).post("/triage", json={"text": "VPN drops"})

    assert response.status_code == 200
    assert response.json()["record_id"] is None
    assert response.json()["status"] is None
    assert response.json()["queue"] == "IT Support"
    assert "could not save" in caplog.text