import pytest
from triageiq.config import load_thresholds

def test_thresholds_file_loads():
    cfg = load_thresholds()
    assert "article_distance_limit" in cfg
    assert "queue" in cfg["thresholds"]

def test_rejects_threshold_above_one(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("article_distance_limit: 0.6\nthresholds:\n  queue: 1.5\n")
    with pytest.raises(ValueError):
        load_thresholds(bad)

def test_rejects_missing_human_review_queue(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("article_distance_limit: 0.6\nthresholds:\n  queue: null\n")
    with pytest.raises(ValueError):
        load_thresholds(bad)