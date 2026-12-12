import pandas as pd
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

df = pd.read_csv(DATA_DIR / "clean.csv")
TEXT_COL = "body"

encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(df[TEXT_COL].tolist(), show_progress_bar=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_embed_model():
    return LogisticRegression(max_iter=1000, class_weight="balanced", C=10)


def compare(label_col):
    counts = df[label_col].value_counts()
    mask = df[label_col].isin(counts[counts >= 10].index)

    y = df.loc[mask, label_col]
    texts = df.loc[mask, TEXT_COL]
    X_embed = embeddings[mask.to_numpy()]

    tfidf_model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    f1_tfidf = cross_val_score(tfidf_model, texts, y, cv=skf, scoring="f1_macro")
    f1_embed = cross_val_score(make_embed_model(), X_embed, y, cv=skf, scoring="f1_macro")
    acc_tfidf = cross_val_score(tfidf_model, texts, y, cv=skf, scoring="accuracy")
    acc_embed = cross_val_score(make_embed_model(), X_embed, y, cv=skf, scoring="accuracy")

    line = (
        f"{label_col} | TF-IDF: acc {acc_tfidf.mean():.4f}, F1 {f1_tfidf.mean():.4f} "
        f"| Embeddings: acc {acc_embed.mean():.4f}, F1 {f1_embed.mean():.4f}"
    )
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a") as f:
        f.write(line + "\n")


for label_col in ["queue", "priority", "type"]:
    compare(label_col)


# the same short tickets that failed on Day 1
short_tickets = [
    "My VPN keeps disconnecting every few minutes and I cannot access the shared drive",
    "I was charged twice for my subscription this month",
    "I forgot my password and need it reset",
]

counts = df["queue"].value_counts()
mask = df["queue"].isin(counts[counts >= 10].index)
final_model = make_embed_model()
final_model.fit(embeddings[mask.to_numpy()], df.loc[mask, "queue"])

short_embeddings = encoder.encode(short_tickets)
probs = final_model.predict_proba(short_embeddings)

print()
for i, ticket in enumerate(short_tickets):
    top3 = probs[i].argsort()[::-1][:3]
    print(ticket)
    for j in top3:
        print("   ", final_model.classes_[j], round(probs[i][j], 3))