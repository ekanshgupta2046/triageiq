import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from triageiq.data.splits import DUPLICATE_THRESHOLD


def make_groups(vectors, threshold=DUPLICATE_THRESHOLD):
    similarity = vectors @ vectors.T
    graph = csr_matrix(similarity >= threshold)
    n_groups, groups = connected_components(graph, directed=False)
    return groups