from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from triageiq.evaluation.learning_curve import make_tfidf_model
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from triageiq.evaluation.learning_curve import C_GRID, make_search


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