import pandas as pd
from pathlib import Path

source = Path("data/dataset2_clean.csv")
output = Path("data/priority_audit_sample.csv")

df = pd.read_csv(source)

samples = []

for priority in ["high", "medium", "low"]:
    group = df[df["priority"] == priority]

    if len(group) < 50:
        raise ValueError(f"Not enough {priority} tickets: {len(group)}")

    selected = group.sample(n=50, random_state=42).copy()
    samples.append(selected)

audit = pd.concat(samples, ignore_index=True)

audit = audit[["id", "body", "priority"]].rename(
    columns={"priority": "original_priority"}
)

audit["reviewed_priority"] = ""
audit["decision"] = ""
audit["reason"] = ""

audit.to_csv(output, index=False)

print("Priority audit sample created!")
print("Total tickets:", len(audit))
print("\nOriginal priority distribution:")
print(audit["original_priority"].value_counts())
print("\nSaved to:", output)
