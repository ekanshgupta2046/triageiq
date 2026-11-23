from datasets import load_dataset

ds = load_dataset("lvogelFH/de-en-support-tickets")
print(ds)

df = ds["train"].to_pandas()
print(df.columns.tolist())
print(df.head())
print(df.shape)

for col in ["type", "queue", "priority", "category", "language"]:
    if col in df.columns:
        print(df[col].value_counts())

df.to_csv("data/raw.csv", index=False)