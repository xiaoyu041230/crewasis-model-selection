"""Holdout splits. All rows of one entry_id stay on one side (no entry leaks across folds)."""
import numpy as np
import pandas as pd

from .schema import LABEL_LAG_DAYS


def group_kfold(df, key="entry_id", k=5, seed=0):
    groups = df[key].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    k = min(k, len(groups))
    folds = np.array_split(groups, k)
    out = []
    for f in folds:
        test = df[key].isin(f).to_numpy()
        out.append((np.where(~test)[0], np.where(test)[0]))
    return out


def leave_one_group_out(df, key):
    """For example key='company' or 'market' (cross-company / cross-market holdout)."""
    return [
        (np.where(df[key] != g)[0], np.where(df[key] == g)[0]) for g in df[key].unique()
    ]


def time_split(df, cutoff):
    """Train on launches before the cutoff whose labels were already known at the cutoff.

    A row's label is only available at window_end + 14 days, so retrieval and fine-tuning
    may use it only if that date is on or before the earliest test launch.
    """
    cutoff = pd.Timestamp(cutoff)
    test = df["launch_date"] >= cutoff
    known = (df["window_end"] + pd.Timedelta(days=LABEL_LAG_DAYS)) <= cutoff
    train = (~test) & known
    return np.where(train)[0], np.where(test)[0]


def near_duplicate_groups(embeddings, attrs, threshold=0.95):
    """Group creatives with cosine > threshold AND identical attribute vector (union-find)."""
    m = len(embeddings)
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    sims = embeddings @ embeddings.T
    for i in range(m):
        for j in range(i + 1, m):
            if sims[i, j] > threshold and attrs[i] == attrs[j]:
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(m)])
