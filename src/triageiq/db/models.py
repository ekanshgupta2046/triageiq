from datetime import datetime
from uuid import UUID
from sqlalchemy import DateTime, ForeignKey, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class TicketRecord(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ticket_text: Mapped[str]
    queue: Mapped[str]
    queue_confidence: Mapped[float]
    queue_auto: Mapped[bool]
    type: Mapped[str]
    type_confidence: Mapped[float]
    type_auto: Mapped[bool]
    priority: Mapped[str]
    priority_confidence: Mapped[float]
    suggested_articles: Mapped[list] = mapped_column(JSONB)
    thread_id: Mapped[UUID | None] = mapped_column(unique=True)

class ApprovalAudit(Base):
    __tablename__ = "approval_audit"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"))
    approver: Mapped[str]
    approved: Mapped[bool]