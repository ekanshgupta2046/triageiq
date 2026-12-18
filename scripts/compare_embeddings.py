import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from triageiq.data.splits import (
    DUPLICATE_THRESHOLD,
    MIN_CLASS_COUNT,
    TEXT_COL,
    embed_texts,
    load_split,
    load_tickets,
)
from triageiq.paths import DATA_DIR, PROJECT_ROOT

SEEDS = [0, 1, 2]
C_GRID = [0.1, 1, 10, 100]
MIN_GAIN = 0.05
CACHE_PATH = DATA_DIR / "embeddings_cache.npz"


def get_embeddings(df):
    ids = df["id"].to_numpy().astype(str)
    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH)
        if np.array_equal(cache["ids"], ids):
            return cache["vectors"]
    vectors = np.array(embed_texts(list(df[TEXT_COL])), dtype=float)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.savez(CACHE_PATH, ids=ids, vectors=vectors)
    return vectors


def make_groups(vectors, threshold=DUPLICATE_THRESHOLD):
    similarity = vectors @ vectors.T
    graph = csr_matrix(similarity >= threshold)
    n_groups, groups = connected_components(graph, directed=False)
    return groups


def make_embed_model():
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def make_tfidf_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def make_search(model, param_name):
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    return GridSearchCV(model, {param_name: C_GRID}, cv=inner, scoring="f1_macro")


def score_folds(model, param_name, X, y, groups):
    f1s, accs = [], []
    for seed in SEEDS:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, test_idx in skf.split(X, y, groups):
            search = make_search(model, param_name)
            search.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
            pred = search.predict(X[test_idx])
            f1s.append(f1_score(y[test_idx], pred, average="macro", zero_division=0))
            accs.append(accuracy_score(y[test_idx], pred))
    return np.array(f1s), np.array(accs)


def score_val(model, param_name, X, y, groups, X_val, y_val):
    search = make_search(model, param_name)
    search.fit(X, y, groups=groups)
    pred = search.predict(X_val)
    f1 = f1_score(y_val, pred, average="macro", zero_division=0)
    return f1, accuracy_score(y_val, pred), search.best_params_


def write(line):
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def compare(label_col):
    counts = train[label_col].value_counts()
    keep = counts[counts >= MIN_CLASS_COUNT].index
    mask = train[label_col].isin(keep).to_numpy()
    val_mask = val[label_col].isin(keep).to_numpy()

    y = train.loc[mask, label_col].to_numpy()
    texts = train.loc[mask, TEXT_COL].to_numpy()
    X_embed = X_train_embed[mask]
    g = groups[mask]

    y_val = val.loc[val_mask, label_col].to_numpy()
    texts_val = val.loc[val_mask, TEXT_COL].to_numpy()
    X_val_embed = X_val_all_embed[val_mask]

    f1_tfidf, acc_tfidf = score_folds(make_tfidf_model(), "clf__C", texts, y, g)
    f1_embed, acc_embed = score_folds(make_embed_model(), "C", X_embed, y, g)
    gain = f1_embed - f1_tfidf

    write(
        f"{label_col} | grouped CV ({len(f1_tfidf)} folds, n={len(y)}) "
        f"| TF-IDF: F1 {f1_tfidf.mean():.3f} +/- {f1_tfidf.std():.3f}, acc {acc_tfidf.mean():.3f} "
        f"| Embeddings: F1 {f1_embed.mean():.3f} +/- {f1_embed.std():.3f}, acc {acc_embed.mean():.3f} "
        f"| gain {gain.mean():+.3f} +/- {gain.std():.3f}"
    )

    val_f1_tfidf, val_acc_tfidf, c_tfidf = score_val(make_tfidf_model(), "clf__C", texts, y, g, texts_val, y_val)
    val_f1_embed, val_acc_embed, c_embed = score_val(make_embed_model(), "C", X_embed, y, g, X_val_embed, y_val)

    switch = gain.mean() >= MIN_GAIN and val_f1_embed >= val_f1_tfidf
    write(
        f"{label_col} | val (n={len(y_val)}) "
        f"| TF-IDF: F1 {val_f1_tfidf:.3f}, acc {val_acc_tfidf:.3f}, {c_tfidf} "
        f"| Embeddings: F1 {val_f1_embed:.3f}, acc {val_acc_embed:.3f}, {c_embed} "
        f"| rule: {'switch to embeddings' if switch else 'keep TF-IDF'}"
    )


df = load_tickets()
train = load_split(df, "train")
val = load_split(df, "val")
assert len(train) == 503 and len(val) == 74, (len(train), len(val))

vectors = get_embeddings(pd.concat([train, val]))
X_train_embed = vectors[: len(train)]
X_val_all_embed = vectors[len(train):]
groups = make_groups(X_train_embed)

sizes = np.bincount(groups)
print(f"groups: {len(sizes)} for {len(train)} tickets, largest {sizes.max()}, "
      f"tickets in groups of 2 or more: {sizes[sizes > 1].sum()}")

write("")
write(f"# grouped CV, TF-IDF vs MiniLM features, groups at cosine >= {DUPLICATE_THRESHOLD}, "
      f"seeds {SEEDS}, C grid {C_GRID}, rule: gain >= {MIN_GAIN} and val not worse")
for label_col in ["queue", "type", "priority"]:
    compare(label_col)