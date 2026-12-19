import numpy as np
import pandas as pd
from triageiq.data.splits import (
    DUPLICATE_THRESHOLD,
    MIN_CLASS_COUNT,
    TEXT_COL,
    embed_texts,
    load_split,
    load_tickets,
)
from triageiq.evaluation.cv import make_groups
from triageiq.evaluation.learning_curve import (
    C_GRID,
    MIN_GAIN,
    N_STEPS,
    SEEDS,
    decide,
    score_curve,
)
from triageiq.paths import DATA_DIR, PROJECT_ROOT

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


def write(line):
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(label_col, train, groups):
    counts = train[label_col].value_counts()
    keep = counts[counts >= MIN_CLASS_COUNT].index
    mask = train[label_col].isin(keep).to_numpy()

    y = train.loc[mask, label_col].to_numpy()
    texts = train.loc[mask, TEXT_COL].to_numpy()
    g = groups[mask]

    f1s, sizes = score_curve(texts, y, g)
    gain, seed_gains, rising = decide(f1s)

    points = " | ".join(
        f"{round(100 * (step + 1) / N_STEPS)}% (about {sizes[step].mean():.0f} tickets): "
        f"F1 {f1s[step].mean():.3f} +/- {f1s[step].std():.3f}"
        for step in range(N_STEPS)
    )
    write(f"{label_col} | learning curve (n={len(y)}) | {points}")
    write(
        f"{label_col} | gain 75% to 100%: {gain.mean():+.3f} "
        f"| per seed {[round(float(s), 3) for s in seed_gains]} "
        f"| rule: {'still rising, more data is worth it' if rising else 'flat, labels or label design are the limit'}"
    )


def main():
    df = load_tickets()
    train = load_split(df, "train")
    val = load_split(df, "val")
    assert len(train) == 503 and len(val) == 74, (len(train), len(val))

    vectors = get_embeddings(pd.concat([train, val]))
    groups = make_groups(vectors[: len(train)])

    write("")
    write(
        f"# learning curve, TF-IDF + LR, training tickets only, groups at cosine >= {DUPLICATE_THRESHOLD}, "
        f"seeds {SEEDS}, C grid {C_GRID}, steps {N_STEPS}, rule: gain 75% to 100% >= {MIN_GAIN} "
        f"and larger than the seed spread"
    )
    for label_col in ["queue", "type", "priority"]:
        run(label_col, train, groups)


if __name__ == "__main__":
    main()