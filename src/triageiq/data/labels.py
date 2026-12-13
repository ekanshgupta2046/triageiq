import yaml
from triageiq.paths import CONFIG_DIR


def load_labels(path=CONFIG_DIR / "labels.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def check_labels(df, label_col, allowed=None):
    allowed = allowed or load_labels()["labels"][label_col]
    unknown = set(df[label_col].dropna().unique()) - set(allowed)
    if unknown:
        raise ValueError(f"unknown values in {label_col}: {sorted(unknown)}")
    return df