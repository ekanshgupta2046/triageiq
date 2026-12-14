from triageiq.data.splits import drop_near_duplicates, load_tickets, make_splits, save_splits

df = load_tickets()
splits = make_splits(df)
kept = drop_near_duplicates(df, splits)
print("near duplicates removed:", len(splits) - len(kept))
save_splits(kept)
print(kept["split"].value_counts())