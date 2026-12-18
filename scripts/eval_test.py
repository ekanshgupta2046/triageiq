import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from triageiq.data.splits import load_split, load_tickets
from triageiq.paths import MODELS_DIR, PROJECT_ROOT
from triageiq.triage import triage_ticket

TEXT_COL = "body"
RESULTS_FILE = PROJECT_ROOT / "results_test.txt"

if RESULTS_FILE.exists():
    raise FileExistsError(f"{RESULTS_FILE} already exists, the test set is used once")

tickets = load_tickets()
train = load_split(tickets, "train")
test = load_split(tickets, "test")
assert len(test) == 64, len(test)


def report(line):
    print(line)
    with open(RESULTS_FILE, "a") as f:
        f.write(line + "\n")


def lower_bound(right, n, z=1.96):
    # lower end of the 95% Wilson interval for right out of n
    p = right / n
    centre = p + z * z / (2 * n)
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


report(f"# final test set result, {len(test)} tickets, models trained on the 503 training tickets, nothing tuned on test")

predictions = {}
for label_col in ["queue", "priority", "type"]:
    model = joblib.load(MODELS_DIR / f"{label_col}_final.joblib")
    y = test[label_col]
    preds = model.predict(test[TEXT_COL])
    predictions[label_col] = preds

    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, average="macro", zero_division=0)
    majority = (y == train[label_col].mode()[0]).mean()
    report(
        f"{label_col} | TF-IDF test ({len(test)} tickets) | accuracy {acc:.4f} "
        f"| macro F1 {f1:.4f} | majority baseline {majority:.4f}"
    )

# type coverage at the 0.49 threshold, taken from the real triage code path
results = [triage_ticket(text) for text in test[TEXT_COL]]
assert [r["type"] for r in results] == list(predictions["type"]), "triage type differs from the saved model"

auto = [(r["type"], truth) for r, truth in zip(results, test["type"]) if r["type_auto"]]
if auto:
    right = sum(p == t for p, t in auto)
    report(
        f"type above threshold | {len(auto)} of {len(test)} tickets | right {right} "
        f"| accuracy {right / len(auto):.4f} | 95% lower bound {lower_bound(right, len(auto)):.4f}"
    )
else:
    report(f"type above threshold | 0 of {len(test)} tickets")