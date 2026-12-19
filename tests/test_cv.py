import numpy as np
from triageiq.evaluation.cv import make_groups


def unit(angle_degrees):
    angle = np.radians(angle_degrees)
    return [np.cos(angle), np.sin(angle)]


def test_near_copies_share_a_group():
    vectors = np.array([unit(0), unit(0), unit(90)])
    groups = make_groups(vectors)
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_a_chain_of_copies_is_one_group():
    # 0 and 20 degrees: cosine 0.94, 20 and 40: 0.94, but 0 and 40: 0.77
    vectors = np.array([unit(0), unit(20), unit(40)])
    groups = make_groups(vectors)
    assert len(set(groups)) == 1