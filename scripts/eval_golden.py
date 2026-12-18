from triageiq.paths import PROJECT_ROOT
from triageiq.data.splits import load_split, load_tickets, embed_texts, DUPLICATE_THRESHOLD
from triageiq.triage import triage_ticket
from triageiq.workflow.graph import route_after_classify, ARTICLE_DISTANCE_LIMIT
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

TEXT_COL = "body"
RESULTS_FILE = PROJECT_ROOT / "results_golden.txt"

golden = pd.read_csv(PROJECT_ROOT / "tests" / "golden" / "tickets.csv", keep_default_na=False)
train = load_split(load_tickets(), "train")


def report(line):
    print(line)
    with open(RESULTS_FILE, "a") as f:
        f.write(line + "\n")

open(RESULTS_FILE, "w").close()


# 1. no golden ticket should be a near-copy of a training ticket
similarity = cosine_similarity(embed_texts(golden["text"].tolist()), embed_texts(train[TEXT_COL].tolist()))
copies = golden[similarity.max(axis=1) >= DUPLICATE_THRESHOLD]["id"].tolist()
report(f"golden | {len(golden)} tickets | near-copies of training tickets: {len(copies)} {copies}")

results = [triage_ticket(text) for text in golden["text"]]

# 2. labels
for label_col in ["queue", "type", "priority"]:
    preds = [r[label_col] for r in results]
    acc = accuracy_score(golden[label_col], preds)
    f1 = f1_score(golden[label_col], preds, average="macro", zero_division=0)
    report(f"golden {label_col} | accuracy {acc:.4f} | macro F1 {f1:.4f}")

lenient = sum(r["queue"] in (row.queue, row.queue_alt) for r, row in zip(results, golden.itertuples()))
report(f"golden queue lenient | accuracy {lenient / len(golden):.4f}")

# 3. articles
has_article = 0
top1 = 0
top3 = 0
no_article = 0
rejected = 0
for r, row in zip(results, golden.itertuples()):
    found = [a["id"] for a in r["suggested_articles"]]
    if row.article_id == "none":
        no_article += 1
        rejected += r["suggested_articles"][0]["distance"] > ARTICLE_DISTANCE_LIMIT
    else:
        has_article += 1
        top1 += found[0] == row.article_id
        top3 += row.article_id in found
report(f"golden article | top1 {top1}/{has_article} | top3 {top3}/{has_article}")
report(f"golden no article | correctly over distance limit {rejected}/{no_article}")

# 4. what the workflow would do
drafted = 0
wrong_drafts = []
for r, row in zip(results, golden.itertuples()):
    if route_after_classify({"triage": r}) == "resolve":
        drafted += 1
        if r["suggested_articles"][0]["id"] != row.article_id:
            wrong_drafts.append(row.id)
report(f"golden workflow | drafted {drafted} | escalated {len(golden) - drafted} | wrong article in draft {len(wrong_drafts)}")
print("wrong drafts:", wrong_drafts)

type_auto = [(r["type"], row.type) for r, row in zip(results, golden.itertuples()) if r["type_auto"]]
if type_auto:
    right = sum(p == t for p, t in type_auto)
    report(f"golden type above threshold | {len(type_auto)} tickets | accuracy {right / len(type_auto):.4f}")

