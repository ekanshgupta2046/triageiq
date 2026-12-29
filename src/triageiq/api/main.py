import sys
sys.path.append("src")

import logging
from contextlib import contextmanager
from functools import lru_cache
from uuid import uuid4

import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, StrictBool
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from triageiq.db.checkpointer import open_checkpointer
from triageiq.db.connection import get_database_url, make_engine
from triageiq.db.repository import add_audit_record, get_ticket_for_update, save_ticket
from triageiq.triage import triage_ticket
from triageiq.workflow.graph import approve, build_graph, run_ticket
from triageiq.api.auth import get_approver

logger = logging.getLogger(__name__)

app = FastAPI(title="TriageIQ")


class Ticket(BaseModel):
    text: str
    
class Decision(BaseModel):
    approved: StrictBool

@lru_cache
def get_engine():
    return make_engine()


def get_session():
    with Session(get_engine()) as session:
        yield session

@contextmanager
def open_workflow():
    load_dotenv()
    with open_checkpointer(get_database_url()) as checkpointer:
        yield build_graph(checkpointer)


@app.get("/")
def home():
    return {"message": "TriageIQ is running"}


@app.post("/triage")
def triage(ticket: Ticket, session: Session = Depends(get_session)):
    thread_id = uuid4()
    try:
        with open_workflow() as workflow:
            state = run_ticket(ticket.text, str(thread_id), workflow)
        result = state["triage"]
    except psycopg.Error:
        logger.exception("could not run the workflow")
        thread_id = None
        state = {}
        result = triage_ticket(ticket.text)

    try:
        result["record_id"] = save_ticket(session, ticket.text, result, thread_id).id
    except SQLAlchemyError:
        logger.exception("could not save the triage result")
        result["record_id"] = None

    result["status"] = None
    result["reason"] = None
    result["proposed_resolution"] = None
    if result["record_id"] is not None and thread_id is not None:
        if "__interrupt__" in state:
            result["status"] = "waiting_for_approval"
            result["proposed_resolution"] = state["resolution"]
        else:
            result["status"] = state["status"]
            result["reason"] = state.get("reason")
    return result

@app.post("/tickets/{record_id}/approval")
def approve_ticket(record_id: int, decision: Decision, session: Session = Depends(get_session), approver: str = Depends(get_approver)):
    try:
        record = get_ticket_for_update(session, record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="ticket not found")
        if record.thread_id is None:
            raise HTTPException(status_code=409, detail="ticket is not waiting for approval")

        thread_id = str(record.thread_id)
        with open_workflow() as workflow:
            state = workflow.get_state({"configurable": {"thread_id": thread_id}})
            if state.next == ("approval",):
                add_audit_record(session, record_id, approver, decision.approved)
                values = approve(thread_id, decision.approved, workflow)
                session.commit()
            else:
                values = state.values
    except (SQLAlchemyError, psycopg.Error):
        logger.exception("could not record the approval")
        raise HTTPException(status_code=503, detail="approval is unavailable, try again later")

    if "approved" not in values:
        raise HTTPException(status_code=409, detail="ticket is not waiting for approval")
    if values["approved"] != decision.approved:
        raise HTTPException(status_code=409, detail="ticket already has a different decision")
    return {"record_id": record_id, "status": values["status"]}