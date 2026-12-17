import pandas as pd
from triageiq.paths import DATA_DIR, PROJECT_ROOT
from triageiq.data.labels import check_labels
from triageiq.data.splits import drop_copies_of, load_extra_tickets, load_split, load_tickets

TEXT_COL = "body"

tickets = load_tickets()
golden = pd.read_csv(PROJECT_ROOT / "tests" / "golden" / "tickets.csv", keep_default_na=False)
held_out = list(load_split(tickets, "val")[TEXT_COL])
held_out += list(load_split(tickets, "test")[TEXT_COL])
held_out += list(golden["text"])

extra = load_extra_tickets()
for label_col in ["queue", "priority", "type"]:
    check_labels(extra, label_col)

print("english rows after cleaning:", len(extra))
extra = extra[~extra["id"].isin(tickets["id"])]
print("after removing exact copies of current data:", len(extra))
extra = drop_copies_of(extra, held_out)
print("after removing near copies of val, test and golden:", len(extra))

extra.to_csv(DATA_DIR / "dataset2_clean.csv", index=False)