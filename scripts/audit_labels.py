import argparse
import pandas as pd
from triageiq.data.labels import check_labels
from triageiq.data.splits import TEXT_COL, ticket_id
from triageiq.paths import DATA_DIR

SEED = 2027
PER_CLASS = {"type": 20, "queue": 10}
KEEP_RATE = 0.8
CHECK_AGREEMENTS = 10
OLD_KEYS = ["audit_key.csv", "audit2_key.csv"]


def read_csv(path):
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")


def write_new(df, path):
    if path.exists():
        raise FileExistsError(f"{path} already exists, not overwriting it")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("wrote", path)


def check_filled(df, col, target):
    if (df[col].str.strip() == "").any():
        raise ValueError(f"some rows have no {col}")
    df[col] = df[col].str.strip()
    check_labels(pd.DataFrame({target: df[col]}), target)


def sample(target, paths):
    df = pd.read_csv(DATA_DIR / "dataset2_clean.csv")
    df["id"] = df[TEXT_COL].apply(ticket_id)
    df = df.drop_duplicates(subset="id")
    for name in OLD_KEYS:
        if (DATA_DIR / name).exists():
            df = df[~df["id"].isin(read_csv(DATA_DIR / name)["id"])]
    picked = pd.concat([
        group.sample(min(PER_CLASS[target], len(group)), random_state=SEED)
        for _, group in df.groupby(target)
    ]).sample(frac=1, random_state=SEED)
    write_new(picked[["id", TEXT_COL]].assign(llm_label=""), paths["blind"])
    write_new(picked[["id", target]], paths["key"])


def compare(target, paths):
    df = read_csv(paths["blind"]).merge(read_csv(paths["key"]), on="id", validate="one_to_one")
    check_filled(df, "llm_label", target)
    agree = df["llm_label"] == df[target]
    extra = df[agree].sample(min(CHECK_AGREEMENTS, agree.sum()), random_state=SEED)
    check = pd.concat([df[~agree], extra]).sample(frac=1, random_state=SEED)
    print(f"disagreements: {(~agree).sum()}, random agreements: {len(extra)}")
    write_new(check[["id", TEXT_COL]].assign(my_label=""), paths["check"])


def score(target, paths):
    df = read_csv(paths["blind"]).merge(read_csv(paths["key"]), on="id", validate="one_to_one")
    check = read_csv(paths["check"])
    check_filled(df, "llm_label", target)
    check_filled(check, "my_label", target)
    df = df.merge(check[["id", "my_label"]], on="id", how="left")
    df["final"] = df["my_label"].fillna(df["llm_label"])

    extra = df[df["my_label"].notna() & (df["llm_label"] == df[target])]
    print(f"LLM confirmed on random agreements: {(extra['my_label'] == extra['llm_label']).sum()}/{len(extra)}")

    for label, group in df.groupby(target):
        matched = (group["final"] == label).sum()
        verdict = "keep" if matched / len(group) >= KEEP_RATE else "drop"
        print(f"{label}: {matched}/{len(group)} {verdict}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "compare", "score"])
    parser.add_argument("--target", choices=list(PER_CLASS), default="type")
    args = parser.parse_args()
    paths = {name: DATA_DIR / f"audit_{args.target}_{name}.csv" for name in ["blind", "key", "check"]}
    {"sample": sample, "compare": compare, "score": score}[args.step](args.target, paths)