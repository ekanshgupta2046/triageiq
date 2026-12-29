import os
import uuid

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

if not os.path.exists("models/queue_final.joblib"):
    pytest.skip("models not trained yet, run scripts/train_final.py first", allow_module_level=True)

from triageiq.db.checkpointer import open_checkpointer
from triageiq.workflow import graph as workflow


def make_triage():
    return {
        "queue": "IT Support",
        "queue_confidence": 0.5,
        "queue_auto": True,
        "type": "Change",
        "type_auto": True,
        "priority": "high",
        "needs_human": False,
        "suggested_articles": [{"id": "kb001", "title": "VPN keeps disconnecting", "distance": 0.2}],
    }


@pytest.fixture
def url():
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
    engine.dispose()
    return url


def test_paused_ticket_survives_a_new_checkpointer(url, monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage())
    thread_id = "test-" + str(uuid.uuid4())

    with open_checkpointer(url) as checkpointer:
        checkpointer.setup()
        app = workflow.build_graph(checkpointer)
        result = workflow.run_ticket("upgrade the server", thread_id, app)
        assert "__interrupt__" in result

    with open_checkpointer(url) as checkpointer:
        app = workflow.build_graph(checkpointer)
        final = workflow.approve(thread_id, True, app)
        assert final["status"] == "approved"
        checkpointer.delete_thread(thread_id)