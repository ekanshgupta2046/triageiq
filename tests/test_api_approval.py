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
    log = {"audit": [], "commits": 0}

    def add_audit_record(session, ticket_id, approver, approved):
        log["audit"].append((ticket_id, approver, approved))

    def commit():
        log["commits"] += 1

    monkeypatch.setenv("APPROVER_TOKENS", "ekku:test-token,asha:other-token")
    monkeypatch.setattr(main, "open_workflow", open_workflow)
    monkeypatch.setattr(main, "get_ticket_for_update", lambda session, record_id: record)
    monkeypatch.setattr(main, "add_audit_record", add_audit_record)
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: SimpleNamespace(commit=commit))
    return workflow, record, log


def send(approved, token="test-token"):
    headers = {}
    if token:
        headers["Authorization"] = "Bearer " + token
    return TestClient(app).post("/tickets/7/approval", json={"approved": approved}, headers=headers)


def still_waiting(workflow, record):
    config = {"configurable": {"thread_id": str(record.thread_id)}}
    return workflow.get_state(config).next == ("approval",)


@pytest.mark.parametrize("approved, status", [(True, "approved"), (False, "rejected_by_human")])
def test_waiting_ticket_takes_the_decision_and_is_audited(monkeypatch, approved, status):
    workflow, record, log = make_ticket(monkeypatch, WAITING)

    response = send(approved)

    assert response.status_code == 200
    assert response.json() == {"record_id": 7, "status": status}
    assert log == {"audit": [(7, "ekku", approved)], "commits": 1}


def test_same_decision_again_does_not_resume_or_audit_twice(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, WAITING)
    send(True)
    monkeypatch.setattr(main, "approve", lambda *args: pytest.fail("resumed twice"))

    response = send(True)

    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    assert len(log["audit"]) == 1


def test_opposite_decision_is_refused(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, WAITING)
    send(True)

    assert send(False).status_code == 409
    assert len(log["audit"]) == 1


def test_missing_ticket_is_not_found(monkeypatch):
    make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "get_ticket_for_update", lambda session, record_id: None)

    assert send(True).status_code == 404


def test_escalated_ticket_cannot_be_approved(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, ESCALATED)

    assert send(True).status_code == 409
    assert log["audit"] == []


def test_ticket_without_a_thread_cannot_be_approved(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, WAITING)
    record.thread_id = None

    assert send(True).status_code == 409


def test_a_string_is_not_a_decision(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, WAITING)

    response = send("false")

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "approved"]
    assert still_waiting(workflow, record)


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_approval_needs_a_valid_token(monkeypatch, token):
    workflow, record, log = make_ticket(monkeypatch, WAITING)

    assert send(True, token).status_code == 401
    assert still_waiting(workflow, record)
    assert log["audit"] == []


def test_approval_is_closed_when_no_tokens_are_configured(monkeypatch):
    workflow, record, log = make_ticket(monkeypatch, WAITING)
    monkeypatch.setenv("APPROVER_TOKENS", "")

    assert send(True).status_code == 503
    assert still_waiting(workflow, record)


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


def test_nothing_is_resumed_when_the_audit_row_cannot_be_written(monkeypatch):
    def down(session, ticket_id, approver, approved):
        raise OperationalError("insert", {}, Exception("down"))

    workflow, record, log = make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "add_audit_record", down)

    assert send(True).status_code == 503
    assert still_waiting(workflow, record)


def test_audit_row_is_not_committed_when_the_resume_fails(monkeypatch):
    def down(*args):
        raise psycopg.OperationalError("down")

    workflow, record, log = make_ticket(monkeypatch, WAITING)
    monkeypatch.setattr(main, "approve", down)

    assert send(True).status_code == 503
    assert log["commits"] == 0