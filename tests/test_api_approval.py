from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.exc import OperationalError

from triageiq.api import main
from triageiq.api.main import app, get_session
from triageiq.workflow import graph


ARTICLE = graph.ARTICLES[0]
WAITING = {
    "queue": "IT Support",
    "queue_auto": False,
    "type": "Incident",
    "type_auto": True,
    "suggested_articles": [{"id": ARTICLE["id"], "title": ARTICLE["title"], "distance": 0.2}],
}
ESCALATED = dict(WAITING, suggested_articles=[])


def make_ticket(monkeypatch, result):
    workflow = graph.build_graph(InMemorySaver())
    thread_id = uuid4()
    monkeypatch.setattr(graph, "triage_ticket", lambda text: dict(result))
    graph.run_ticket("VPN drops", str(thread_id), workflow)

    @contextmanager
    def open_workflow():
        yield workflow

    record = SimpleNamespace(id=7, thread_id=thread_id)
    monkeypatch.setattr(main, "open_workflow", open_workflow)
    monkeypatch.setattr(main, "get_ticket_for_update", lambda session, record_id: record)
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: None)
    return workflow, record


def send(approved):
    return TestClient(app).post("/tickets/7/approval", json={"approved": approved})


@pytest.mark.parametrize("approved, status", [(True, "approved"), (False, "rejected_by_human")])
def test_waiting_ticket_takes_the_decision(monkeypatch, approved, status):
    make_ticket(monkeypatch, WAITING)

    response = send(approved)

    assert response.status_code == 200
    assert response.json() == {"record_id": 7, "status": status}


def test_same_decision_again_does_not_resume_twice(monkeypatch):
    make_ticket(monkeypatch, WAITING)
    send(True)
    monkeypatch.setattr(main, "approve", lambda *args: pytest.fail("resumed twice"))

    response = send(True)

    assert response.status_code == 200
    assert response.json()["status"] == "approved"


def test_opposite_decision_is_refused(monkeypatch):
    make_ticket(monkeypatch, WAITING)
    send(True)

    assert send(False).status_code == 409


def test_missing_ticket_is_not_found(monkeypatch):
    make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "get_ticket_for_update", lambda session, record_id: None)

    assert send(True).status_code == 404


def test_escalated_ticket_cannot_be_approved(monkeypatch):
    make_ticket(monkeypatch, ESCALATED)

    assert send(True).status_code == 409


def test_ticket_without_a_thread_cannot_be_approved(monkeypatch):
    workflow, record = make_ticket(monkeypatch, WAITING)
    record.thread_id = None

    assert send(True).status_code == 409


def test_a_string_is_not_a_decision(monkeypatch):
    workflow, record = make_ticket(monkeypatch, WAITING)

    response = send("false")
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "approved"]
    config = {"configurable": {"thread_id": str(record.thread_id)}}
    assert workflow.get_state(config).next == ("approval",)


def test_approval_fails_closed_when_the_database_is_down(monkeypatch):
    def down(session, record_id):
        raise OperationalError("select", {}, Exception("down"))

    make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "get_ticket_for_update", down)

    assert send(True).status_code == 503


def test_approval_fails_closed_when_the_workflow_cannot_run(monkeypatch):
    @contextmanager
    def broken_workflow():
        raise psycopg.OperationalError("down")
        yield

    make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "open_workflow", broken_workflow)

    assert send(True).status_code == 503