"""add thread_id to tickets"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade():
    op.add_column("tickets", sa.Column("thread_id", sa.Uuid(), nullable=True))
    op.create_unique_constraint("tickets_thread_id_key", "tickets", ["thread_id"])


def downgrade():
    op.drop_constraint("tickets_thread_id_key", "tickets", type_="unique")
    op.drop_column("tickets", "thread_id")