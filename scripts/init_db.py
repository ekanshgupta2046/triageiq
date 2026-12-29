from pathlib import Path

from alembic import command
from alembic.config import Config
from dotenv import load_dotenv

from triageiq.db.checkpointer import open_checkpointer
from triageiq.db.connection import get_database_url


if __name__ == "__main__":
    load_dotenv()
    command.upgrade(Config(Path(__file__).resolve().parents[1] / "alembic.ini"), "head")
    print("tickets table ready")

    with open_checkpointer(get_database_url()) as checkpointer:
        checkpointer.setup()
    print("checkpoint tables ready")