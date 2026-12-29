from triageiq.db.models import TicketRecord


def test_ticket_table_has_the_triage_columns():
    columns = set(TicketRecord.__table__.columns.keys())
    assert columns == {
        "id", "created_at", "ticket_text",
        "queue", "queue_confidence", "queue_auto",
        "type", "type_confidence", "type_auto",
        "priority", "priority_confidence",
        "suggested_articles", "thread_id",
    }