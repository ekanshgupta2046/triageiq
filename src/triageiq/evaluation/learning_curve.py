import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def nested_subsets(y, groups, n_steps, seed):
    X_unused = np.zeros(len(y))
    splitter = StratifiedGroupKFold(n_splits=n_steps, shuffle=True, random_state=seed)
    chunks = [chunk for _, chunk in splitter.split(X_unused, y, groups)]
    subsets = []
    for step in range(1, n_steps + 1):
        subsets.append(np.sort(np.concatenate(chunks[:step])))
    return subsets