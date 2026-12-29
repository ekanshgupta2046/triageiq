"""create tickets table"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None


def upgrade():
    op.create_table(
        "tickets",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("ticket_text", sa.String(), nullable=False),
        sa.Column("queue", sa.String(), nullable=False),
        sa.Column("queue_confidence", sa.Float(), nullable=False),
        sa.Column("queue_auto", sa.Boolean(), nullable=False),
        sa.Column("type", sa.String(), nullable=False),
        sa.Column("type_confidence", sa.Float(), nullable=False),
        sa.Column("type_auto", sa.Boolean(), nullable=False),
        sa.Column("priority", sa.String(), nullable=False),
        sa.Column("priority_confidence", sa.Float(), nullable=False),
        sa.Column("suggested_articles", postgresql.JSONB(), nullable=False),
    )


def downgrade():
    op.drop_table("tickets")