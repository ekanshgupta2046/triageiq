from pathlib import Path
import yaml
from triageiq.paths import CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "thresholds.yaml"

def check_thresholds(cfg):
    if cfg["article_distance_limit"] <= 0:
        raise ValueError("article_distance_limit must be positive")
    for name, value in cfg["thresholds"].items():
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"threshold for {name} must be between 0 and 1 or null")
    if not cfg.get("human_review_queue"):
        raise ValueError("human_review_queue must be set")

def load_thresholds(path=CONFIG_PATH):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    check_thresholds(cfg)
    return cfg