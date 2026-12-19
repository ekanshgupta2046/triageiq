import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

C_GRID = [0.1, 1, 10, 100]
SEEDS = [0, 1, 2]
MIN_GAIN = 0.03

def nested_subsets(y, groups, n_steps, seed):
    X_unused = np.zeros(len(y))
    splitter = StratifiedGroupKFold(n_splits=n_steps, shuffle=True, random_state=seed)
    chunks = [chunk for _, chunk in splitter.split(X_unused, y, groups)]
    subsets = []
    for step in range(1, n_steps + 1):
        subsets.append(np.sort(np.concatenate(chunks[:step])))
    return subsets

def make_tfidf_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

def make_search(model, param_name):
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    return GridSearchCV(model, {param_name: C_GRID}, cv=inner, scoring="f1_macro")

def decide(f1s):
    gain = f1s[-1] - f1s[-2]
    seed_gains = gain.reshape(len(SEEDS), -1).mean(axis=1)
    rising = bool(gain.mean() >= MIN_GAIN and gain.mean() > seed_gains.std())
    return gain, seed_gains, rising