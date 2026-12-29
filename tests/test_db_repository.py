import os
from uuid import uuid4
import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, select,text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from triageiq.db.models import Base, TicketRecord
from triageiq.db.repository import save_ticket


@pytest.fixture
def session():
    load_dotenv()
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if not url.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must point to a database ending in _test")

    engine = create_engine(url, connect_args={"connect_timeout": 3})
    try:
        with engine.connect():
            pass
    except OperationalError as e:
        pytest.skip(f"cannot connect to the test database: {e}")

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_save_ticket_stores_the_triage_result(session):
    result = {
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
        "suggested_articles": [{"id": "kb-1", "title": "VPN drops", "distance": 0.3}],
    }

    thread_id = uuid4()
    record_id = save_ticket(session, "My VPN keeps dropping", result, thread_id).id
    session.expire_all()
    saved = session.execute(select(TicketRecord)).scalar_one()

    assert saved.id == record_id
    assert saved.ticket_text == "My VPN keeps dropping"
    assert saved.queue == "IT Support"
    assert saved.type_auto is True
    assert saved.suggested_articles == result["suggested_articles"]
    assert saved.created_at is not None
    assert saved.thread_id == thread_id

def test_get_ticket_for_update_locks_the_row(session):
    from triageiq.db import repository

    result = {
        "queue": "IT Support", "queue_confidence": 0.41, "queue_auto": False,
        "type": "Incident", "type_confidence": 0.82, "type_auto": True,
        "priority": "high", "priority_confidence": 0.55, "suggested_articles": [],
    }
    record_id = save_ticket(session, "VPN drops", result, uuid4()).id

    try:
        repository.get_ticket_for_update(session, record_id)
        with Session(session.get_bind()) as other:
            other.execute(text("SET lock_timeout = '500ms'"))
            with pytest.raises(OperationalError):
                repository.get_ticket_for_update(other, record_id)
    finally:
        session.rollback()

def test_add_audit_record_stores_who_decided(session):
    from triageiq.db import repository

    result = {
        "queue": "IT Support", "queue_confidence": 0.41, "queue_auto": False,
        "type": "Incident", "type_confidence": 0.82, "type_auto": True,
        "priority": "high", "priority_confidence": 0.55, "suggested_articles": [],
    }
    record_id = save_ticket(session, "VPN drops", result, uuid4()).id

    repository.add_audit_record(session, record_id, "ekku", True)
    session.commit()

    row = session.execute(text("SELECT ticket_id, approver, approved FROM approval_audit")).one()
    assert tuple(row) == (record_id, "ekku", True)