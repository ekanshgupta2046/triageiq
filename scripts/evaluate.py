import os
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay

df = pd.read_csv(DATA_DIR / "clean.csv")
TEXT_COL = "body"

os.makedirs("docs", exist_ok=True)


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def evaluate(label_col):
    data = df.dropna(subset=[label_col]).copy()
    counts = data[label_col].value_counts()
    keep = counts[counts >= 10].index
    data = data[data[label_col].isin(keep)]

    X = data[TEXT_COL]
    y = data[label_col]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_scores = cross_val_score(make_model(), X, y, cv=skf, scoring="f1_macro")
    acc_scores = cross_val_score(make_model(), X, y, cv=skf, scoring="accuracy")

    majority = y.value_counts(normalize=True).iloc[0]

    line = (
        f"{label_col} | TF-IDF 5-fold CV | accuracy {acc_scores.mean():.4f} +/- {acc_scores.std():.4f} "
        f"| macro F1 {f1_scores.mean():.4f} +/- {f1_scores.std():.4f} | majority baseline {majority:.4f}"
    )
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a") as f:
        f.write(line + "\n")

    preds = cross_val_predict(make_model(), X, y, cv=skf)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(y, preds, ax=ax, xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    fig.savefig(f"docs/confusion_{label_col}.png")
    plt.close(fig)


for label_col in ["queue", "priority", "type"]:
    evaluate(label_col)