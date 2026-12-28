import sys
sys.path.append("src")

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from triageiq.db.connection import make_engine
from triageiq.db.repository import save_ticket
from triageiq.triage import triage_ticket

logger = logging.getLogger(__name__)

app = FastAPI(title="TriageIQ")


class Ticket(BaseModel):
    text: str


@lru_cache
def get_engine():
    return make_engine()


def get_session():
    with Session(get_engine()) as session:
        yield session


@app.get("/")
def home():
    return {"message": "TriageIQ is running"}


@app.post("/triage")
def triage(ticket: Ticket, session: Session = Depends(get_session)):
    result = triage_ticket(ticket.text)
    try:
        result["record_id"] = save_ticket(session, ticket.text, result).id
    except SQLAlchemyError:
        logger.exception("could not save the triage result")
        result["record_id"] = None
    return result