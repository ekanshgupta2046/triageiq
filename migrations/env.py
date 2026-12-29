from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine

from triageiq.db.connection import get_database_url
from triageiq.db.models import Base

CHECKPOINT_TABLES = {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}


def include_name(name, type_, parent_names):
    if type_ == "table":
        return name not in CHECKPOINT_TABLES
    return True


url = context.config.attributes.get("database_url")
if not url:
    load_dotenv()
    url = get_database_url()

engine = create_engine(url, connect_args={"connect_timeout": 3}, hide_parameters=True)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, include_name=include_name)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()