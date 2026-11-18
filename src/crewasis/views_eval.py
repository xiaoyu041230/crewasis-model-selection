"""Retrain all models on views-proxy rows and add paired cluster-bootstrap intervals.

VIEWS PROXY, NOT PURCHASES. Weighted log loss per model, 95% interval and paired difference
against R1 (resampling channels, 2,000 draws). Same folds and weights for every model.

    PYTHONPATH=src python3 -m crewasis.views_eval data/views_rows_20k.csv
"""
import sys

import numpy as np
import pandas as pd

from .run_eval import default_factories, evaluate
from .schema import load_rows
from .splits import group_kfold

N_BOOT = 2000


def main(path):
    df = load_rows(path)
    table, preds = evaluate(df, default_factories(), group_kfold(df, k=5))
    pd.set_option("display.width", 200)
    print(table[["log_loss", "brier", "mae_pp", "ece"]].round(5).to_string(), "\n")
    n, y = df["n"].to_numpy(float), df["y"].to_numpy(float)
    w = n / n.sum()
    loss = {}
    for k, p in preds.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        loss[k] = w * 0 + (-(y * np.log(p) + (n - y) * np.log(1 - p)) / n)  # per-row log loss
    clusters = [np.where(df["entry_id"].to_numpy() == c)[0] for c in df["entry_id"].unique()]
    rng = np.random.default_rng(0)
    names = list(loss)
    draws = np.empty((N_BOOT, len(names)))
    for b in range(N_BOOT):
        idx = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        ww = n[idx] / n[idx].sum()
        draws[b] = [(ww * loss[m][idx]).sum() for m in names]
    ref = names.index("R1")
    print("Weighted log loss, 95% cluster-bootstrap interval; paired difference vs R1 (negative = better):")
    for j, m in enumerate(names):
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        d = np.percentile(draws[:, j] - draws[:, ref], [2.5, 97.5])
        pt = (w * loss[m]).sum()
        print(f"  {m:7s} {pt:.4f} [{lo:.4f}, {hi:.4f}]   vs R1 [{d[0]:+.4f}, {d[1]:+.4f}]"
              + ("" if m == "R1" else "  (excludes 0)" if d[0] > 0 or d[1] < 0 else ""))


if __name__ == "__main__":
    main(sys.argv[1])
