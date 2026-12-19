import numpy as np
from triageiq.evaluation.learning_curve import nested_subsets
N_STEPS = 4


def make_data():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 4, size=80)
    groups = np.repeat(np.arange(80), sizes)
    y = rng.integers(0, 3, size=len(groups))
    return y, groups


def test_last_subset_is_everything():
    y, groups = make_data()
    subsets = nested_subsets(y, groups, N_STEPS, seed=0)
    assert len(subsets) == N_STEPS
    assert np.array_equal(np.sort(subsets[-1]), np.arange(len(y)))


def test_subsets_are_nested_and_growing():
    y, groups = make_data()
    subsets = nested_subsets(y, groups, N_STEPS, seed=0)
    for small, big in zip(subsets[:-1], subsets[1:]):
        assert np.isin(small, big).all()
        assert len(big) > len(small)


def test_a_group_is_never_split():
    y, groups = make_data()
    subsets = nested_subsets(y, groups, N_STEPS, seed=0)
    for subset in subsets:
        inside = set(groups[subset])
        everyone_in_those_groups = np.flatnonzero(np.isin(groups, list(inside)))
        assert set(everyone_in_those_groups) == set(subset)


def test_sizes_are_close_to_the_fractions():
    y, groups = make_data()
    subsets = nested_subsets(y, groups, N_STEPS, seed=0)
    for step, subset in enumerate(subsets, start=1):
        expected = len(y) * step / N_STEPS
        assert abs(len(subset) - expected) <= 0.1 * len(y)


def test_same_seed_same_result_other_seed_differs():
    y, groups = make_data()
    a = nested_subsets(y, groups, N_STEPS, seed=0)
    b = nested_subsets(y, groups, N_STEPS, seed=0)
    c = nested_subsets(y, groups, N_STEPS, seed=1)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    assert not np.array_equal(a[0], c[0])

def make_skewed_data():
    groups = np.repeat(np.arange(60), 3)
    y = np.where(groups % 6 == 0, 1, 0)
    return y, groups


def test_class_mix_is_kept_in_every_subset():
    y, groups = make_skewed_data()
    subsets = nested_subsets(y, groups, N_STEPS, seed=0)
    overall = np.bincount(y) / len(y)
    for subset in subsets:
        share = np.bincount(y[subset], minlength=len(overall)) / len(subset)
        assert np.abs(share - overall).max() < 0.05