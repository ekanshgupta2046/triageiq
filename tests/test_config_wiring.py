from triageiq import triage
from triageiq.workflow import graph as workflow
from triageiq.config import load_thresholds

def test_triage_thresholds_come_from_yaml():
    cfg = load_thresholds()
    assert triage.THRESHOLDS["queue"] == cfg["thresholds"]["queue"]
    assert triage.THRESHOLDS["type"] == cfg["thresholds"]["type"]

def test_workflow_distance_limit_comes_from_yaml():
    cfg = load_thresholds()
    assert workflow.ARTICLE_DISTANCE_LIMIT == cfg["article_distance_limit"]

def test_high_thresholds_force_a_human(monkeypatch):
    monkeypatch.setitem(triage.THRESHOLDS, "queue", 1.01)
    monkeypatch.setitem(triage.THRESHOLDS, "type", 1.01)
    r = triage.triage_ticket("I was charged twice for my last invoice")
    assert r["needs_human"]

def test_zero_thresholds_allow_auto_handling(monkeypatch):
    monkeypatch.setitem(triage.THRESHOLDS, "queue", 0.0)
    monkeypatch.setitem(triage.THRESHOLDS, "type", 0.0)
    r = triage.triage_ticket("I was charged twice for my last invoice")
    assert not r["needs_human"]

def test_null_threshold_never_auto_handles(monkeypatch):
    monkeypatch.setitem(triage.THRESHOLDS, "queue", None)
    r = triage.triage_ticket("I was charged twice for my last invoice")
    assert not r["queue_auto"]

def test_workflow_human_review_queue_comes_from_yaml():
    cfg = load_thresholds()
    assert workflow.HUMAN_REVIEW_QUEUE == cfg["human_review_queue"]