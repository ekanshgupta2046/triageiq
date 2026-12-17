import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from triageiq.paths import CONFIG_DIR, DATA_DIR

TEXT_COL = "body"
MIN_CLASS_COUNT = 10
SEED = 42
SPLITS_PATH = CONFIG_DIR / "splits.csv"
DUPLICATE_THRESHOLD = 0.92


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

def make_splits(df, seed=SEED):
    df = df.sort_values("id")
    train, rest = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["queue"])
    val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=rest["queue"])
    parts = {"train": train, "val": val, "test": test}
    return pd.concat([pd.DataFrame({"id": part["id"], "split": name}) for name, part in parts.items()])


def save_splits(splits, path=SPLITS_PATH):
    if path.exists():
        raise FileExistsError(f"{path} already exists, the split is frozen")
    splits.to_csv(path, index=False)


def load_split(df, name, path=SPLITS_PATH):
    splits = pd.read_csv(path, dtype=str)
    missing = set(splits["id"]) - set(df["id"])
    if missing:
        raise ValueError(f"{len(missing)} saved ids are not in the data")
    ids = splits.loc[splits["split"] == name, "id"]
    return df[df["id"].isin(ids)].sort_values("id")

def embed_texts(texts):
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()(texts)


def drop_near_duplicates(df, splits, embed=embed_texts, threshold=DUPLICATE_THRESHOLD):
    bodies = df.set_index("id")[TEXT_COL]
    vectors = np.array(embed(list(bodies.loc[splits["id"]])))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    names = splits["split"].to_numpy()
    keep = np.ones(len(splits), dtype=bool)
    for name, earlier in [("val", ["train"]), ("test", ["train", "val"])]:
        rows = np.where(names == name)[0]
        others = np.where(np.isin(names, earlier) & keep)[0]
        similarity = vectors[rows] @ vectors[others].T
        keep[rows] = similarity.max(axis=1) < threshold
    return splits[keep]

def load_extra_tickets(path=DATA_DIR / "raw" / "dataset2.csv"):
    df = pd.read_csv(path)
    df = df[df["language"] == "en"]
    df = df.dropna(subset=[TEXT_COL, "queue", "priority", "type"])
    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df = df[df[TEXT_COL].str.len() > 20]
    df = df.drop_duplicates(subset=[TEXT_COL])
    return add_ids(df)


def drop_copies_of(df, texts, embed=embed_texts, threshold=DUPLICATE_THRESHOLD):
    vectors = np.array(embed(list(df[TEXT_COL])))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    others = np.array(embed(list(texts)))
    others = others / np.linalg.norm(others, axis=1, keepdims=True)
    similarity = vectors @ others.T
    return df[similarity.max(axis=1) < threshold]