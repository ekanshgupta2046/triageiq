import numpy as np
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

FEATURES = "tfidf"    # "embed" or "tfidf", use the one that scored better in Block 3
LABEL = "priority"
TEXT_COL = "body"

df = pd.read_csv(DATA_DIR / "clean.csv")
counts = df[LABEL].value_counts()
data = df[df[LABEL].isin(counts[counts >= 10].index)].reset_index(drop=True)
y = data[LABEL]

if FEATURES == "embed":
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    X = encoder.encode(data[TEXT_COL].tolist())
    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=10)
else:
    X = data[TEXT_COL]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
probs = cross_val_predict(model, X, y, cv=skf, method="predict_proba")

classes = np.array(sorted(y.unique()))
preds = classes[probs.argmax(axis=1)]
conf = probs.max(axis=1)
correct = preds == y.to_numpy()

# 1. reliability table: does higher confidence really mean higher accuracy?
edges = np.quantile(conf, np.linspace(0, 1, 11))
print("confidence band | tickets | accuracy in band")
for i in range(10):
    low, high = edges[i], edges[i + 1]
    if i == 9:
        band = (conf >= low) & (conf <= high)
    else:
        band = (conf >= low) & (conf < high)
    n = int(band.sum())
    if n == 0:
        continue
    print(f"{low:.3f} to {high:.3f} | {n} | {correct[band].mean() * 100:.1f}%")

# threshold ranges depend on how many classes the label has
if LABEL == "queue":
    GRID = np.arange(0.15, 0.32, 0.01)
    SEARCH = np.arange(0.15, 0.40, 0.01)
else:
    GRID = np.arange(0.30, 0.95, 0.05)
    SEARCH = np.arange(0.30, 0.95, 0.01)

# 2. threshold table
print()
print("threshold | auto-handled | tickets | accuracy on auto-handled")
for t in GRID:
    auto = conf >= t
    n = int(auto.sum())
    if n == 0:
        print(f"{t:.2f} | 0.0% | 0 | n/a")
        continue
    print(f"{t:.2f} | {auto.mean() * 100:.1f}% | {n} | {correct[auto].mean() * 100:.1f}%")

# 3. choose on one half, report on the other half
rng = np.random.RandomState(42)
idx = rng.permutation(len(conf))
half = len(idx) // 2
pick, report = idx[:half], idx[half:]

TARGET = 0.90
best_t = None
for t in SEARCH:
    auto = conf[pick] >= t
    if auto.sum() >= 20 and correct[pick][auto].mean() >= TARGET:
        best_t = t
        break

print()
if best_t is None:
    print("no threshold reached the target on the picking half")
else:
    auto = conf[report] >= best_t
    print(f"threshold {best_t:.2f} chosen on half A")
    print(f"half B: auto-handled {auto.mean() * 100:.1f}% ({int(auto.sum())} tickets), accuracy {correct[report][auto].mean() * 100:.1f}%")


