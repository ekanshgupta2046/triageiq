from datasets import load_dataset
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT

ds = load_dataset("lvogelFH/de-en-support-tickets")
print(ds)

df = ds["train"].to_pandas()
print(df.columns.tolist())
print(df.head())
print(df.shape)

for col in ["type", "queue", "priority", "category", "language"]:
    if col in df.columns:
        print(df[col].value_counts())

df.to_csv(DATA_DIR / "raw.csv", index=False)