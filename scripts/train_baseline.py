import os
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, accuracy_score

df = pd.read_csv(DATA_DIR / "clean.csv")
TEXT_COL = "body"

os.makedirs("models", exist_ok=True)


def train_one(label_col):
    data = df.copy()

    # drop very rare classes so the split works
    counts = data[label_col].value_counts()
    keep = counts[counts >= 10].index
    data = data[data[label_col].isin(keep)]

    X_train, X_test, y_train, y_test = train_test_split(
        data[TEXT_COL],
        data[label_col],
        test_size=0.2,
        random_state=42,
        stratify=data[label_col],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")

    print("=" * 50)
    print("label:", label_col)
    print("train size:", len(X_train), "test size:", len(X_test))
    print("accuracy:", round(acc, 4))
    print("macro F1:", round(macro_f1, 4))
    print(classification_report(y_test, preds))

    with open(PROJECT_ROOT / "results.txt", "a") as f:
        f.write(f"{label_col} | train {len(X_train)} | test {len(X_test)} | acc {acc:.4f} | macro F1 {macro_f1:.4f}\n")

    joblib.dump(model, MODELS_DIR / f"{label_col}_model.joblib")


train_one("queue")
train_one("priority")