import pandas as pd
from triageiq.paths import DATA_DIR, PROJECT_ROOT
from triageiq.data.splits import load_split, load_tickets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

TEXT_COL = "body"

tickets = load_tickets()
train = load_split(tickets, "train")
val = load_split(tickets, "val")
golden = pd.read_csv(PROJECT_ROOT / "tests" / "golden" / "tickets.csv", keep_default_na=False)
golden = golden.rename(columns={"text": TEXT_COL})
extra = pd.read_csv(DATA_DIR / "dataset2_clean.csv")


def report(line):
    print(line)
    with open(PROJECT_ROOT / "results.txt", "a") as f:
        f.write(line + "\n")


def compare(label_col, name, train_data):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(train_data[TEXT_COL], train_data[label_col])

    for set_name, data in [("val", val), ("golden", golden)]:
        y = data[label_col]
        preds = model.predict(data[TEXT_COL])
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro", zero_division=0)
        majority = (y == train[label_col].mode()[0]).mean()
        report(
            f"compare {label_col} | {name} | train {len(train_data)} | {set_name} "
            f"| accuracy {acc:.4f} | macro F1 {f1:.4f} | majority {majority:.4f}"
        )


both = pd.concat([train, extra])
for label_col in ["queue", "type", "priority"]:
    compare(label_col, "old only", train)
    compare(label_col, "old + new", both)

compare("type", "old + new without Problem", pd.concat([train, extra[extra["type"] != "Problem"]]))