import pandas as pd

d = pd.read_csv("data/audit_model_results.csv")

for source, group in d.groupby("source"):
    print(f"\n===== {source.upper()} =====")

    print("\nTYPE: existing vs predicted")
    print(pd.crosstab(
        group["existing_type"],
        group["predicted_type"]
    ).to_string())

    print("\nPRIORITY: existing vs predicted")
    print(pd.crosstab(
        group["existing_priority"],
        group["predicted_priority"]
    ).to_string())
