import pandas as pd

from triageiq.paths import DATA_DIR
from triageiq.data.splits import load_tickets, load_split

SEED = 42

# Load original tickets and preserve the frozen test set.
original = load_tickets()
train = load_split(original, "train")
val = load_split(original, "val")

original_audit = pd.concat([train, val])
original_audit = original_audit.sample(
    n=min(100, len(original_audit)),
    random_state=SEED
).copy()

original_audit["source"] = "original"

# Load the cleaned Dataset 2.
extra = pd.read_csv(DATA_DIR / "dataset2_clean.csv")

# Remove any exact ID overlap with the original dataset.
extra = extra[~extra["id"].isin(original["id"])]

extra_audit = extra.sample(
    n=min(200, len(extra)),
    random_state=SEED
).copy()

extra_audit["source"] = "dataset2"

# Combine and shuffle so the sources are not grouped together.
audit = pd.concat(
    [original_audit, extra_audit],
    ignore_index=True
)

audit = audit.sample(frac=1, random_state=SEED).reset_index(drop=True)

# Keep original labels hidden.
audit = audit[["id", "source", "body"]].copy()

audit["reviewed_type"] = ""
audit["reviewed_priority"] = ""
audit["uncertainty"] = ""
audit["notes"] = ""

output = DATA_DIR / "audit_blind.csv"
audit.to_csv(output, index=False)

print("Blind audit created.")
print("Total tickets:", len(audit))
print("\nSource distribution:")
print(audit["source"].value_counts())
print("\nColumns:", audit.columns.tolist())
print("Saved to:", output)
