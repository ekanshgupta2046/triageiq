import os
import pytest

if not os.path.exists("models/queue_final.joblib"):
    pytest.skip("models not trained yet, run scripts/train_final.py first", allow_module_level=True)

from triageiq.workflow import graph as workflow


def make_triage(distance=0.2, type_name="Incident", type_auto=True, queue_auto=True):
    return {
        "queue": "IT Support",
        "queue_confidence": 0.5,
        "queue_auto": queue_auto,
        "type": type_name,
        "type_auto": type_auto,
        "priority": "high",
        "needs_human": not queue_auto,
        "suggested_articles": [{"id": "kb001", "title": "VPN keeps disconnecting", "distance": distance}],
    }


def test_far_article_escalates():
    state = {"triage": make_triage(distance=0.99)}
    assert workflow.route_after_classify(state) == "escalate"


def test_confident_problem_ticket_escalates():
    state = {"triage": make_triage(type_name="Problem")}
    assert workflow.route_after_classify(state) == "escalate"


def test_close_article_goes_to_resolve():
    state = {"triage": make_triage()}
    assert workflow.route_after_classify(state) == "resolve"


def test_unsure_type_escalates():
    state = {"triage": make_triage(type_auto=False)}
    assert workflow.route_after_classify(state) == "escalate"


def test_confident_incident_still_needs_approval(monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage(queue_auto=False))
    result = workflow.run_ticket("vpn keeps dropping", "test-incident")
    assert "__interrupt__" in result

def test_pause_and_resume_with_approval(monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage(type_name="Change"))
    result = workflow.run_ticket("upgrade the server", "test-approve")
    assert "__interrupt__" in result
    final = workflow.approve("test-approve", True)
    assert final["status"] == "approved"


def test_pause_and_resume_with_rejection(monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage(type_name="Change"))
    result = workflow.run_ticket("upgrade the server", "test-reject")
    assert "__interrupt__" in result
    final = workflow.approve("test-reject", False)
    assert final["status"] == "rejected_by_human"

def test_non_boolean_decision_is_not_accepted(monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage(type_name="Change"))
    result = workflow.run_ticket("upgrade the server", "test-bad-decision")
    assert "__interrupt__" in result
    for bad in ["no", "false", "reject", "yes", 1, 0, None]:
        with pytest.raises(ValueError):
            workflow.approve("test-bad-decision", bad)
    config = {"configurable": {"thread_id": "test-bad-decision"}}
    assert workflow.graph.get_state(config).next == ("approval",)
    final = workflow.approve("test-bad-decision", True)
    assert final["status"] == "approved"

def test_route_and_reason_agree():
    for type_name in ["Incident", "Problem"]:
        for type_auto in [True, False]:
            for distance in [0.2, 0.99]:
                state = {"triage": make_triage(distance=distance, type_name=type_name, type_auto=type_auto)}
                reason = workflow.escalate_node(state)["reason"]
                if workflow.route_after_classify(state) == "escalate":
                    assert reason != ""
                else:
                    assert reason == ""


def test_empty_article_list_escalates():
    t = make_triage()
    t["suggested_articles"] = []
    assert workflow.route_after_classify({"triage": t}) == "escalate"


def test_empty_article_list_ends_escalated(monkeypatch):
    t = make_triage()
    t["suggested_articles"] = []
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: t)
    result = workflow.run_ticket("vpn keeps dropping", "test-no-article")
    assert result["status"] == "escalated"
    assert result["reason"] == "no close knowledge base article"

def test_unknown_article_id_escalates():
    t = make_triage()
    t["suggested_articles"] = [{"id": "kb999", "title": "Not in the file", "distance": 0.2}]
    assert workflow.route_after_classify({"triage": t}) == "escalate"


def test_unknown_article_id_ends_escalated(monkeypatch):
    t = make_triage()
    t["suggested_articles"] = [{"id": "kb999", "title": "Not in the file", "distance": 0.2}]
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: t)
    result = workflow.run_ticket("vpn keeps dropping", "test-unknown-article")
    assert result["status"] == "escalated"
    assert result["reason"] == "article missing from the knowledge base file"

def test_rejected_draft_goes_to_human_review(monkeypatch):
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: make_triage(type_name="Change"))
    workflow.run_ticket("upgrade the server", "test-reject-owner")
    final = workflow.approve("test-reject-owner", False)
    assert final["status"] == "rejected_by_human"
    assert final["queue_assignment"] == "human review"
    assert final["reason"] == "draft rejected by human"


def test_escalated_ticket_goes_to_human_review(monkeypatch):
    t = make_triage()
    t["suggested_articles"] = []
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: t)
    result = workflow.run_ticket("vpn keeps dropping", "test-escalate-owner")
    assert result["status"] == "escalated"
    assert result["queue_assignment"] == "human review"

def test_approval_shows_the_top_three_articles(monkeypatch):
    t = make_triage(type_name="Change")
    t["suggested_articles"] = [
        {"id": "kb001", "title": "VPN keeps disconnecting", "distance": 0.2},
        {"id": "kb002", "title": "Password reset", "distance": 0.5},
        {"id": "kb003", "title": "Printer offline", "distance": 0.6},
    ]
    monkeypatch.setattr(workflow, "triage_ticket", lambda text: t)
    result = workflow.run_ticket("upgrade the server", "test-candidates")
    payload = result["__interrupt__"][0].value
    assert [a["id"] for a in payload["candidate_articles"]] == ["kb001", "kb002", "kb003"]
    assert payload["candidate_articles"][1]["distance"] == 0.5