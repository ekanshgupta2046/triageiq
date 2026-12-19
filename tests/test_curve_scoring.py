from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from triageiq.evaluation.learning_curve import make_tfidf_model
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from triageiq.evaluation.learning_curve import C_GRID, make_search
import numpy as np
from triageiq.evaluation.learning_curve import decide


def test_tfidf_model_has_the_agreed_settings():
    model = make_tfidf_model()
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    assert isinstance(tfidf, TfidfVectorizer)
    assert tfidf.max_features == 20000
    assert tfidf.ngram_range == (1, 2)
    assert tfidf.stop_words == "english"
    assert isinstance(clf, LogisticRegression)
    assert clf.class_weight == "balanced"
    assert clf.max_iter == 1000


def test_tfidf_model_learns_a_toy_problem():
    texts = ["printer jam paper", "printer toner empty", "vpn login fails", "vpn token expired"] * 3
    labels = ["print", "print", "vpn", "vpn"] * 3
    model = make_tfidf_model().fit(texts, labels)
    assert list(model.predict(["printer out of paper", "cannot login to vpn"])) == ["print", "vpn"]

def test_search_uses_the_c_grid_and_grouped_inner_folds():
    search = make_search(make_tfidf_model(), "clf__C")
    assert isinstance(search, GridSearchCV)
    assert search.param_grid == {"clf__C": C_GRID}
    assert search.scoring == "f1_macro"
    assert isinstance(search.cv, StratifiedGroupKFold)
    assert search.cv.n_splits == 3
    assert search.cv.shuffle is True
    assert search.cv.random_state == 42

def f1s_with_seed_gains(seed_gains):
    # 4 steps, 3 seeds x 5 folds; the 75% row is 0.5 everywhere
    f1s = np.full((4, 15), 0.5)
    f1s[3] = 0.5 + np.repeat(seed_gains, 5)
    return f1s


def test_a_big_steady_gain_is_rising():
    gain, seed_gains, rising = decide(f1s_with_seed_gains([0.05, 0.05, 0.05]))
    assert np.isclose(gain.mean(), 0.05)
    assert rising is True


def test_a_small_gain_is_flat():
    gain, seed_gains, rising = decide(f1s_with_seed_gains([0.02, 0.02, 0.02]))
    assert rising is False


def test_a_gain_smaller_than_the_seed_spread_is_flat():
    # mean gain 0.04 passes the threshold, but the seeds disagree by more than that
    gain, seed_gains, rising = decide(f1s_with_seed_gains([-0.02, 0.04, 0.10]))
    assert np.isclose(gain.mean(), 0.04)
    assert rising is False