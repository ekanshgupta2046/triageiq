import pandas as pd
import pytest
from triageiq.data.splits import add_ids, drop_rare_classes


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