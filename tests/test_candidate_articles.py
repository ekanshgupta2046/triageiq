import os
import pytest

if not os.path.exists("chroma_db") or not os.path.exists("models/queue_final.joblib"):
    pytest.skip("knowledge base or models not built yet", allow_module_level=True)

from triageiq.workflow.graph import candidate_articles


ARTICLES_FOUND = [
    {"id": "kb001", "title": "VPN drops", "distance": 0.31},
    {"id": "kb002", "title": "Password reset", "distance": 0.52},
    {"id": "kb003", "title": "Printer offline", "distance": 0.61},
    {"id": "kb004", "title": "Email setup", "distance": 0.70},
]


def test_candidate_articles_keeps_the_top_three_in_order():
    result = candidate_articles({"suggested_articles": ARTICLES_FOUND})
    assert [a["id"] for a in result] == ["kb001", "kb002", "kb003"]


def test_candidate_articles_has_id_title_and_distance_only():
    result = candidate_articles({"suggested_articles": ARTICLES_FOUND})
    assert result[0] == {"id": "kb001", "title": "VPN drops", "distance": 0.31}


def test_candidate_articles_is_empty_when_there_are_no_articles():
    assert candidate_articles({"suggested_articles": []}) == []
    assert candidate_articles({}) == []