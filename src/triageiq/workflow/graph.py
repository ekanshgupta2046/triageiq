from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from triageiq.config import load_thresholds

from triageiq.triage import triage_ticket
from triageiq.retrieval.kb_articles import ARTICLES

ARTICLE_DISTANCE_LIMIT = load_thresholds()["article_distance_limit"]

ARTICLE_BY_ID = {a["id"]: a for a in ARTICLES}


class TicketState(TypedDict, total=False):
    ticket_text: str
    triage: dict
    resolution: str
    queue_assignment: str
    status: str
    reason: str
    approved: bool


def classify_node(state):
    result = triage_ticket(state["ticket_text"])
    return {"triage": result}


def route_after_classify(state):
    t = state["triage"]
    best = t["suggested_articles"][0]
    if best["distance"] > ARTICLE_DISTANCE_LIMIT:
        return "escalate"
    if t["type_auto"] and t["type"] == "Problem":
        return "escalate"
    return "resolve"


def resolve_node(state):
    t = state["triage"]
    best = t["suggested_articles"][0]
    article = ARTICLE_BY_ID[best["id"]]
    resolution = "Suggested fix (" + article["title"] + "): " + article["text"]

    if t["queue_auto"]:
        queue_assignment = "assigned to " + t["queue"]
    else:
        queue_assignment = "queue needs human review (suggested: " + t["queue"] + ")"

    return {"resolution": resolution, "queue_assignment": queue_assignment}


def route_after_resolve(state):
    t = state["triage"]
    if t["type_auto"] and t["type"] in ("Incident", "Request"):
        return "finish"
    return "approval"


def finish_node(state):
    return {"status": "auto_resolved"}


def approval_node(state):
    decision = interrupt({
        "question": "Approve this resolution?",
        "ticket": state["ticket_text"],
        "proposed_resolution": state["resolution"],
    })
    if decision:
        return {"status": "approved", "approved": True}
    return {"status": "rejected_by_human", "approved": False}


def escalate_node(state):
    t = state["triage"]
    best = t["suggested_articles"][0]
    reasons = []
    if best["distance"] > ARTICLE_DISTANCE_LIMIT:
        reasons.append("no close knowledge base article")
    if t["type_auto"] and t["type"] == "Problem":
        reasons.append("problem ticket needs investigation")
    return {"status": "escalated", "reason": "; ".join(reasons)}


builder = StateGraph(TicketState)
builder.add_node("classify", classify_node)
builder.add_node("resolve", resolve_node)
builder.add_node("finish", finish_node)
builder.add_node("approval", approval_node)
builder.add_node("escalate", escalate_node)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_after_classify, {"resolve": "resolve", "escalate": "escalate"})
builder.add_conditional_edges("resolve", route_after_resolve, {"finish": "finish", "approval": "approval"})
builder.add_edge("finish", END)
builder.add_edge("approval", END)
builder.add_edge("escalate", END)

graph = builder.compile(checkpointer=InMemorySaver())


def run_ticket(text, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"ticket_text": text}, config)


def approve(thread_id, decision):
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume=decision), config)


if __name__ == "__main__":
    tickets = [
        "My VPN keeps dropping every few minutes",
        "What time does the cafeteria open?",
        "We would like to upgrade the production database server next weekend, please approve the change window.",
    ]
    for i, text in enumerate(tickets):
        thread_id = "demo-" + str(i)
        result = run_ticket(text, thread_id)
        print(text[:70])
        if "__interrupt__" in result:
            print("   paused, waiting for a human to approve")
            final = approve(thread_id, True)
            print("   after approval:", final["status"])
        else:
            print("   status:", result["status"], "|", result.get("reason", ""), "|", result.get("queue_assignment", ""))