from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from triageiq.config import load_thresholds

from triageiq.triage import triage_ticket
from triageiq.retrieval.kb_articles import ARTICLES

ARTICLE_DISTANCE_LIMIT = load_thresholds()["article_distance_limit"]
HUMAN_REVIEW_QUEUE = load_thresholds()["human_review_queue"]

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

def escalation_reasons(t):
    reasons = []
    articles = t.get("suggested_articles")
    if not t["type_auto"]:
        reasons.append("ticket type is not confident")
    if not articles or articles[0]["distance"] > ARTICLE_DISTANCE_LIMIT:
        reasons.append("no close knowledge base article")
    if t["type_auto"] and t["type"] == "Problem":
        reasons.append("problem ticket needs investigation")
    if articles and articles[0]["id"] not in ARTICLE_BY_ID:
        reasons.append("article missing from the knowledge base file")
    return reasons


def route_after_classify(state):
    if escalation_reasons(state["triage"]):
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



def approval_node(state):
    decision = interrupt({
        "question": "Approve this resolution?",
        "ticket": state["ticket_text"],
        "proposed_resolution": state["resolution"],
        "candidate_articles": candidate_articles(state["triage"]),
    })
    if decision is True:
        return {"status": "approved", "approved": True}
    return {"status": "rejected_by_human", "approved": False, "queue_assignment": HUMAN_REVIEW_QUEUE, "reason": "draft rejected by human"}


def escalate_node(state):
    reasons = escalation_reasons(state["triage"])
    return {"status": "escalated", "reason": "; ".join(reasons), "queue_assignment": HUMAN_REVIEW_QUEUE}

def candidate_articles(t):
    articles = t.get("suggested_articles") or []
    out = []
    for a in articles[:3]:
        out.append({"id": a["id"], "title": a["title"], "distance": a["distance"]})
    return out


builder = StateGraph(TicketState)
builder.add_node("classify", classify_node)
builder.add_node("resolve", resolve_node)
builder.add_node("approval", approval_node)
builder.add_node("escalate", escalate_node)
builder.add_edge("resolve", "approval")

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_after_classify, {"resolve": "resolve", "escalate": "escalate"})
builder.add_edge("approval", END)
builder.add_edge("escalate", END)

def build_graph(checkpointer):
    return builder.compile(checkpointer=checkpointer)


graph = build_graph(InMemorySaver())


def run_ticket(text, thread_id, app=None):
    if app is None:
        app = graph
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke({"ticket_text": text}, config)

def check_decision(decision):
    if isinstance(decision, bool):
        return decision
    raise ValueError("approval decision must be True or False, got " + repr(decision))


def approve(thread_id, decision, app=None):
    decision = check_decision(decision)
    if app is None:
        app = graph
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(Command(resume=decision), config)


if __name__ == "__main__":
    import uuid
    from dotenv import load_dotenv
    from triageiq.db.checkpointer import open_checkpointer
    from triageiq.db.connection import get_database_url

    load_dotenv()
    tickets = [
        "Dear Support Team, I am writing to report an incident. Since this morning my VPN connection has been disconnecting every few minutes and I cannot access internal systems. Please investigate this issue urgently.",
        "My VPN keeps dropping every few minutes",
        "What time does the cafeteria open?",
        "We would like to upgrade the production database server next weekend, please approve the change window.",
    ]
    with open_checkpointer(get_database_url()) as checkpointer:
        app = build_graph(checkpointer)
        for text in tickets:
            thread_id = "demo-" + str(uuid.uuid4())
            result = run_ticket(text, thread_id, app)
            print(text[:70])
            if "__interrupt__" in result:
                print("   paused, waiting for a human to approve")
                final = approve(thread_id, True, app)
                print("   after approval:", final["status"])
            else:
                print("   status:", result["status"], "|", result.get("reason", ""), "|", result.get("queue_assignment", ""))