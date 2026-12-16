import sys
import numpy as np
from triageiq.paths import MODELS_DIR
from triageiq.data.splits import load_split, load_tickets
import joblib

LABEL = sys.argv[1] if len(sys.argv) > 1 else "priority"
TEXT_COL = "body"

tickets = load_tickets()
data = load_split(tickets, "val")
y = data[LABEL]

model = joblib.load(MODELS_DIR / f"{LABEL}_final.joblib")
X = data[TEXT_COL]
probs = model.predict_proba(X)

classes = model.classes_
preds = classes[probs.argmax(axis=1)]
conf = probs.max(axis=1)
correct = preds == y.to_numpy()
print(f"label: {LABEL}, val tickets: {len(data)}")

# 1. reliability table: does higher confidence really mean higher accuracy?
edges = np.quantile(conf, np.linspace(0, 1, 6))
print("confidence band | tickets | accuracy in band")
for i in range(5):
    low, high = edges[i], edges[i + 1]
    if i == 4:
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
else:
    GRID = np.arange(0.30, 0.95, 0.05)
SEARCH = np.arange(0.10, 0.95, 0.01)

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
# 3. choose on val, test stays untouched
TARGET = 0.90
MIN_TICKETS = 20
best_t = None
for t in SEARCH[::-1]:
    auto = conf >= t
    if auto.sum() < MIN_TICKETS:
        continue
    if correct[auto].mean() < TARGET:
        break
    best_t = t

print()
if best_t is None:
    print("no threshold reached the target on val")
else:
    auto = conf >= best_t
    n = int(auto.sum())
    p = correct[auto].mean()
    z = 1.96
    lower = (p + z*z/(2*n) - z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    print(f"threshold {best_t:.2f}: auto-handled {auto.mean() * 100:.1f}% ({n} tickets), accuracy {p * 100:.1f}%")
    print(f"95% lower bound on accuracy: {lower * 100:.1f}%")


