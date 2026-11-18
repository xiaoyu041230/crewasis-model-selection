"""Evaluation metrics. All are exposure-weighted (weight = n) and identical for every model."""
from itertools import combinations

import numpy as np


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def log_loss(y, n, p):
    y, n, p = map(np.asarray, (y, n, _clip(p)))
    return float(-(y * np.log(p) + (n - y) * np.log(1 - p)).sum() / n.sum())


def brier(y, n, p):
    """Exposure-level Brier: (p - r)^2 + r(1 - r). The second term is model-independent."""
    y, n = np.asarray(y, float), np.asarray(n, float)
    p, r = _clip(p), y / n
    return float((n * ((p - r) ** 2 + r * (1 - r))).sum() / n.sum())


def brier_model_part(y, n, p):
    y, n = np.asarray(y, float), np.asarray(n, float)
    p, r = _clip(p), y / n
    return float((n * (p - r) ** 2).sum() / n.sum())


def mae_pp(y, n, p):
    """Primary MAE: exposure-weighted mean |p - r| in percentage points."""
    y, n = np.asarray(y, float), np.asarray(n, float)
    return float((n * np.abs(_clip(p) - y / n)).sum() / n.sum() * 100)


def ece(y, n, p, bins=10):
    """Exposure-weighted expected calibration error with quantile bins."""
    y, n, p = np.asarray(y, float), np.asarray(n, float), _clip(p)
    order = np.argsort(p)
    chunks = np.array_split(order, min(bins, len(p)))
    total, err = n.sum(), 0.0
    for idx in chunks:
        if len(idx) == 0:
            continue
        w = n[idx].sum()
        err += w / total * abs((n[idx] * p[idx]).sum() / w - y[idx].sum() / w)
    return float(err)


def bias_pp_by_group(df, p, group_col):
    """Secondary: aggregate bias (predicted minus actual rate, in pp) per holdout group."""
    out = {}
    p = _clip(p)
    for g, idx in df.groupby(group_col).groups.items():
        idx = list(idx)
        n = df.loc[idx, "n"].to_numpy(float)
        y = df.loc[idx, "y"].to_numpy(float)
        out[g] = float(((n * p[idx]).sum() / n.sum() - y.sum() / n.sum()) * 100)
    return out


def pairwise(df, p, group_cols=("entry_id", "segment", "channel", "window_start"), z_crit=1.96):
    """Pairwise ranking inside one entry x segment x channel x window.

    Pairs whose true rates are not separable (|z| < z_crit) are reported as unorderable and
    left out. Remaining pairs are weighted by min(n_i, n_j); an equal-weight accuracy is also
    returned. Ties in prediction count as half.
    """
    p = np.asarray(p, float)
    conc_w = tot_w = conc_e = tot_e = unorder = 0.0
    for _, idx in df.groupby(list(group_cols)).groups.items():
        idx = list(idx)
        for i, j in combinations(idx, 2):
            ni, nj = float(df.at[i, "n"]), float(df.at[j, "n"])
            yi, yj = float(df.at[i, "y"]), float(df.at[j, "y"])
            ri, rj = yi / ni, yj / nj
            pooled = (yi + yj) / (ni + nj)
            se = np.sqrt(max(pooled * (1 - pooled), 1e-12) * (1 / ni + 1 / nj))
            if abs(ri - rj) / se < z_crit:
                unorder += 1
                continue
            truth = np.sign(ri - rj)
            pred = np.sign(p[i] - p[j])
            hit = 1.0 if pred == truth else (0.5 if pred == 0 else 0.0)
            w = min(ni, nj)
            conc_w += hit * w
            tot_w += w
            conc_e += hit
            tot_e += 1
    return {
        "pair_acc_weighted": conc_w / tot_w if tot_w else float("nan"),
        "pair_acc_equal": conc_e / tot_e if tot_e else float("nan"),
        "pairs_scored": int(tot_e),
        "pairs_unorderable": int(unorder),
    }


def summarize(df, p):
    y, n = df["y"].to_numpy(), df["n"].to_numpy()
    out = {
        "log_loss": log_loss(y, n, p),
        "brier": brier(y, n, p),
        "brier_model_part": brier_model_part(y, n, p),
        "mae_pp": mae_pp(y, n, p),
        "ece": ece(y, n, p),
    }
    out.update(pairwise(df.reset_index(drop=True), p))
    return out
