import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError

from triageiq.db.checkpointer import open_checkpointer
from triageiq.db.models import Base


def clean(engine):
    Base.metadata.drop_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))


@pytest.fixture
def database():
    load_dotenv()
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    if not url.endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must point to a database ending in _test")

    engine = create_engine(url, connect_args={"connect_timeout": 3}, hide_parameters=True)
    try:
        with engine.connect():
            pass
    except OperationalError as e:
        pytest.skip(f"cannot connect to the test database: {e}")

    config = Config(Path(__file__).resolve().parents[1] / "alembic.ini")
    config.attributes["database_url"] = url

    clean(engine)
    yield engine, config, url
    clean(engine)
    engine.dispose()


def test_migrations_match_the_models(database):
    engine, config, url = database
    with open_checkpointer(url) as checkpointer:
        checkpointer.setup()

    command.upgrade(config, "head")
    command.check(config)

    command.downgrade(config, "base")
    assert not inspect(engine).has_table("tickets")


def test_thread_id_migration_keeps_old_rows(database):
    engine, config, url = database
    command.upgrade(config, "0001")
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO tickets (ticket_text, queue, queue_confidence, queue_auto, "
            "type, type_confidence, type_auto, priority, priority_confidence, suggested_articles) "
            "VALUES ('old ticket', 'IT Support', 0.4, false, 'Incident', 0.8, true, 'high', 0.5, '[]')"
        ))

    command.upgrade(config, "head")

    with engine.connect() as connection:
        assert connection.execute(text("SELECT thread_id FROM tickets")).scalar_one() is None
    unique_columns = [c["column_names"] for c in inspect(engine).get_unique_constraints("tickets")]
    assert ["thread_id"] in unique_columns