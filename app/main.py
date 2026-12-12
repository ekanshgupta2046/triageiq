import sys
sys.path.append("src")

from fastapi import FastAPI
from pydantic import BaseModel
from triageiq.triage import triage_ticket

app = FastAPI(title="TriageIQ")


class Ticket(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "TriageIQ is running"}


@app.post("/triage")
def triage(ticket: Ticket):
    return triage_ticket(ticket.text)