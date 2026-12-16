import os
from triageiq.paths import MODELS_DIR, PROJECT_ROOT
from triageiq.data.splits import load_split, load_tickets
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

tickets = load_tickets()
train = load_split(tickets, "train")
data = load_split(tickets, "val")
TEXT_COL = "body"

os.makedirs(PROJECT_ROOT / "docs", exist_ok=True)


def evaluate(label_col):
    model = joblib.load(MODELS_DIR / f"{label_col}_final.joblib")

    X = data[TEXT_COL]
    y = data[label_col]

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, average="macro")

    majority = (y == train[label_col].mode()[0]).mean()

    line = (
        f"{label_col} | TF-IDF val ({len(data)} tickets) | accuracy {acc:.4f} "
        f"| macro F1 {f1:.4f} | majority baseline {majority:.4f}"
    )
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a") as f:
        f.write(line + "\n")

    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(y, preds, ax=ax, xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    fig.savefig(PROJECT_ROOT / "docs" / f"confusion_{label_col}.png")
    plt.close(fig)


for label_col in ["queue", "priority", "type"]:
    evaluate(label_col)