import os
import pytest

if not os.path.exists("models/queue_final.joblib"):
    pytest.skip("models not trained yet, run src/train_final.py first", allow_module_level=True)

from fastapi.testclient import TestClient
from triageiq.triage import triage_ticket
from triageiq.api.main import app

client = TestClient(app)


def test_triage_returns_all_fields():
    result = triage_ticket("My VPN keeps disconnecting every few minutes")
    for key in ["queue", "queue_confidence", "queue_auto", "type", "type_auto",
                "priority", "needs_human", "suggested_articles"]:
        assert key in result
    assert len(result["suggested_articles"]) == 3


def test_confidence_is_a_probability():
    result = triage_ticket("I forgot my password and need it reset")
    assert 0 <= result["queue_confidence"] <= 1


def test_very_short_ticket_does_not_crash():
    result = triage_ticket("help")
    assert isinstance(result["needs_human"], bool)


def test_needs_human_matches_queue_threshold():
    result = triage_ticket("help")
    assert result["needs_human"] == (not result["queue_auto"])


def test_known_billing_ticket_goes_to_billing():
    text = ("Dear Customer Support, I noticed that my credit card was charged twice for this "
            "month's subscription. Please review the billing records and issue a refund for "
            "the duplicate payment.")
    result = triage_ticket(text)
    assert result["queue"] == "Billing and Payments"


def test_api_triage_endpoint():
    response = client.post("/triage", json={"text": "I was charged twice for my subscription this month"})
    assert response.status_code == 200
    assert "queue" in response.json()


def test_api_rejects_missing_text():
    response = client.post("/triage", json={})
    assert response.status_code == 422