import os
from triageiq.paths import MODELS_DIR, PROJECT_ROOT
from triageiq.data.splits import load_split, load_tickets
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TEXT_COL = "body"

df = load_split(load_tickets(), "train")
os.makedirs(MODELS_DIR, exist_ok=True)

for label_col in ["queue", "priority", "type"]:
    y = df[label_col]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(df[TEXT_COL], y)

    joblib.dump(model, MODELS_DIR / f"{label_col}_final.joblib")
    print("saved", label_col)