import os
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TEXT_COL = "body"

df = pd.read_csv(DATA_DIR / "clean.csv")
os.makedirs("models", exist_ok=True)

for label_col in ["queue", "priority", "type"]:
    counts = df[label_col].value_counts()
    mask = df[label_col].isin(counts[counts >= 10].index)
    y = df.loc[mask, label_col]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(df.loc[mask, TEXT_COL], y)

    joblib.dump(model, MODELS_DIR / f"{label_col}_final.joblib")
    print("saved", label_col)