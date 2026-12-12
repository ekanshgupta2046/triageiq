import pandas as pd
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

df = pd.read_csv(DATA_DIR / "raw.csv")
TEXT_COL = "body"

def safe_detect(text):
    try:
        return detect(str(text))
    except Exception:
        return "unknown"

df["language"] = df[TEXT_COL].apply(safe_detect)
print(df["language"].value_counts())

df = df[df["language"] == "en"]
df = df.dropna(subset=[TEXT_COL, "queue", "priority"])
df = df.drop_duplicates(subset=[TEXT_COL])
df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
df = df[df[TEXT_COL].str.len() > 20]

print("rows after cleaning:", len(df))
print(df["queue"].value_counts())
print(df["priority"].value_counts())

df.to_csv(DATA_DIR / "clean.csv", index=False)