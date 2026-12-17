import pandas as pd
import pytest
from triageiq.data.splits import add_ids, drop_rare_classes, load_split, make_splits, save_splits, drop_near_duplicates,drop_copies_of

def make_df(bodies, queues):
    return pd.DataFrame({
        "body": bodies,
        "queue": queues,
        "priority": ["low"] * len(bodies),
        "type": ["Incident"] * len(bodies),
    })


def test_ids_do_not_depend_on_row_order():
    df = make_df(["first ticket", "second ticket"], ["A", "A"])
    forward = add_ids(df)
    backward = add_ids(df.iloc[::-1])
    assert dict(zip(forward["body"], forward["id"])) == dict(zip(backward["body"], backward["id"]))


def test_repeated_body_is_rejected():
    df = make_df(["same ticket", "same ticket"], ["A", "A"])
    with pytest.raises(ValueError):
        add_ids(df)


def test_rare_class_is_dropped():
    df = make_df(["one", "two", "three"], ["A", "A", "B"])
    result = drop_rare_classes(df, min_count=2)
    assert list(result["queue"]) == ["A", "A"]

def make_ticket_df():
    return add_ids(make_df([f"ticket number {i}" for i in range(40)], ["A", "B"] * 20))


def test_splits_cover_every_ticket_once():
    df = make_ticket_df()
    splits = make_splits(df)
    assert sorted(splits["id"]) == sorted(df["id"])
    assert splits["split"].value_counts().to_dict() == {"train": 28, "val": 6, "test": 6}


def test_splits_do_not_depend_on_row_order():
    df = make_ticket_df()
    assert make_splits(df).equals(make_splits(df.iloc[::-1]))


def test_saved_split_is_not_overwritten(tmp_path):
    path = tmp_path / "splits.csv"
    splits = make_splits(make_ticket_df())
    save_splits(splits, path)
    with pytest.raises(FileExistsError):
        save_splits(splits, path)


def test_missing_ticket_is_reported(tmp_path):
    path = tmp_path / "splits.csv"
    df = make_ticket_df()
    save_splits(make_splits(df), path)
    with pytest.raises(ValueError):
        load_split(df.iloc[1:], "train", path)

def test_near_duplicates_are_removed_from_val_and_test():
    df = add_ids(make_df(["a", "b", "c", "d"], ["A"] * 4))
    splits = pd.DataFrame({"id": df["id"], "split": ["train", "val", "test", "test"]})
    vectors = {"a": [1, 0], "b": [1, 0.01], "c": [0, 1], "d": [1, 0.02]}
    result = drop_near_duplicates(df, splits, embed=lambda texts: [vectors[t] for t in texts])
    assert list(result["split"]) == ["train", "test"]

def test_drop_copies_of_removes_close_rows():
    df = pd.DataFrame({"body": ["same ticket", "different ticket"]})
    vectors = {"same ticket": [1.0, 0.0], "different ticket": [0.0, 1.0], "held out": [1.0, 0.0]}
    kept = drop_copies_of(df, ["held out"], embed=lambda texts: [vectors[t] for t in texts])
    assert list(kept["body"]) == ["different ticket"]