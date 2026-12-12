import os
import pytest

if not os.path.exists("chroma_db") or not os.path.exists("models/queue_final.joblib"):
    pytest.skip("knowledge base or models not built yet", allow_module_level=True)

from triageiq.retrieval.retrieve import retrieve
from triageiq.workflow.graph import ARTICLE_DISTANCE_LIMIT
from triageiq.evaluation.sample_tickets import UNRELATED, HARD_NEGATIVES, FORMAL_MATCHING, FORMAL_NEGATIVES


def top_distance(text):
    return retrieve(text, k=1)[0]["distance"]


def test_unrelated_tickets_are_beyond_the_cutoff():
    for text in UNRELATED:
        assert top_distance(text) > ARTICLE_DISTANCE_LIMIT


def test_it_tickets_without_article_are_beyond_the_cutoff():
    for text in HARD_NEGATIVES:
        assert top_distance(text) > ARTICLE_DISTANCE_LIMIT


def test_formal_tickets_without_article_are_beyond_the_cutoff():
    for text in FORMAL_NEGATIVES:
        assert top_distance(text) > ARTICLE_DISTANCE_LIMIT


def test_formal_tickets_with_article_are_within_the_cutoff():
    for text in FORMAL_MATCHING:
        assert top_distance(text) <= ARTICLE_DISTANCE_LIMIT