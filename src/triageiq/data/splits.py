import hashlib

import pandas as pd
from triageiq.paths import DATA_DIR

TEXT_COL = "body"
MIN_CLASS_COUNT = 10


def ticket_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def add_ids(df):
    df = df.copy()
    df["id"] = df[TEXT_COL].apply(ticket_id)
    if df["id"].duplicated().any():
        raise ValueError("duplicate ticket ids, check for repeated bodies")
    return df


def drop_rare_classes(df, min_count=MIN_CLASS_COUNT):
    for label_col in ["queue", "priority", "type"]:
        counts = df[label_col].value_counts()
        rare = counts[counts < min_count].index
        df = df[~df[label_col].isin(rare)]
    return df


def load_tickets(path=DATA_DIR / "clean.csv"):
    df = pd.read_csv(path)
    return drop_rare_classes(add_ids(df))