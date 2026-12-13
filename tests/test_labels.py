import pandas as pd
import pytest
from triageiq.data.labels import check_labels, load_labels


def test_labels_file_has_all_three_labels():
    assert set(load_labels()["labels"]) == {"queue", "priority", "type"}


def test_unknown_label_value_is_rejected():
    df = pd.DataFrame({"type": ["Incident", "Banana"]})
    with pytest.raises(ValueError):
        check_labels(df, "type", allowed=["Incident", "Request"])


def test_known_values_pass():
    df = pd.DataFrame({"type": ["Incident", "Request"]})
    assert check_labels(df, "type", allowed=["Incident", "Request"]) is df