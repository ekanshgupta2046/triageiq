from triageiq.db.models import TicketRecord,ApprovalAudit


def save_ticket(session, ticket_text, result, thread_id=None):
    record = TicketRecord(
        ticket_text=ticket_text,
        queue=result["queue"],
        queue_confidence=result["queue_confidence"],
        queue_auto=result["queue_auto"],
        type=result["type"],
        type_confidence=result["type_confidence"],
        type_auto=result["type_auto"],
        priority=result["priority"],
        priority_confidence=result["priority_confidence"],
        suggested_articles=result["suggested_articles"],
        thread_id=thread_id,
    )
    session.add(record)
    session.commit()
    return record

def get_ticket_for_update(session, record_id):
    return session.get(TicketRecord, record_id, with_for_update=True)

def add_audit_record(session, ticket_id, approver, approved):
    session.add(ApprovalAudit(ticket_id=ticket_id, approver=approver, approved=approved))
    session.flush()