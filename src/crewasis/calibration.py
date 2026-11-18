"""One calibration step applied identically to every candidate (reported before and after)."""
import numpy as np
from scipy.optimize import minimize

from .schema import logit, sigmoid
from .models import Model


def fit_platt(p, y, n, ridge=1e-3):
    """logit(p_cal) = a * logit(p) + b, fit by exposure-weighted binomial log loss."""
    z = logit(np.asarray(p, float))
    y, n = np.asarray(y, float), np.asarray(n, float)
    w = n / n.sum()

    def loss(ab):
        q = np.clip(sigmoid(ab[0] * z + ab[1]), 1e-9, 1 - 1e-9)
        ll = -(w * (y / n * np.log(q) + (1 - y / n) * np.log(1 - q))).sum()
        return ll + ridge * ((ab[0] - 1) ** 2 + ab[1] ** 2)

    res = minimize(loss, x0=[1.0, 0.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


class Calibrated(Model):
    """Wraps a model; holds out a share of training entries to fit the Platt step."""

    def __init__(self, base, cal_frac=0.25, seed=0):
        self.base = base
        self.cal_frac = cal_frac
        self.seed = seed
        self.name = base.name + "+cal"
        self.a, self.b = 1.0, 0.0

    def fit(self, train):
        ids = train["entry_id"].unique()
        rng = np.random.default_rng(self.seed)
        rng.shuffle(ids)
        n_cal = max(1, int(round(len(ids) * self.cal_frac))) if len(ids) > 3 else 0
        cal_ids = set(ids[:n_cal])
        is_cal = train["entry_id"].isin(cal_ids).to_numpy()
        fit_df, cal_df = train[~is_cal], train[is_cal]
        self.base.fit(fit_df)
        if len(cal_df) >= 3:
            p = self.base.predict(cal_df)
            self.a, self.b = fit_platt(p, cal_df["y"], cal_df["n"])
        return self

    def predict(self, df):
        return sigmoid(self.a * logit(self.base.predict(df)) + self.b)
