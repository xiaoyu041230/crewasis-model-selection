"""Run the shared models on the 33-event proxy list. PROXY ONLY, NOT FOR MODEL SELECTION.

The proxy list has no exposures or purchases, so each event becomes one row with n=1 and
y=1 if the event was a hit (downloads/rank went up), y=0 if it was a miss or flat. Rows with
no outcome figure are dropped. Features are launch-time only: brand, category, event type,
market, year, plus any creative note recorded before the event. The reported lift itself is
never an input.

    PYTHONPATH=src python3 -m crewasis.proxy_eval docs/proxy-event-list.csv
"""
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .calibration import Calibrated
from .candidates import ATextRegression, BRetrievalGBM
from .models import R0HistoricalMean, R1StructuredLogit, R2EmbeddingPCALogit
from .schema import prepare

FACTORIES = {
    "R0": R0HistoricalMean, "R1": R1StructuredLogit, "R2": R2EmbeddingPCALogit,
    "A": ATextRegression, "B": BRetrievalGBM,
}


def to_rows(path):
    raw = pd.read_csv(path)
    raw = raw[raw["label"].isin(["hit", "miss", "flat"])].reset_index(drop=True)
    start = raw["window"].str.split(" to ").str[0].str.strip()
    start = start.where(start.str.len() != 7, start + "-01")
    launch = pd.to_datetime(start)
    note = raw["launch_time_info"].fillna("")
    note = note.where(~note.str.contains("not collected"), "")  # keep real facts only
    text = (raw["category"] + " " + raw["event_type"].str.replace("_", " ") + " market "
            + raw["market"].str.split().str[0] + " year " + launch.dt.year.astype(str) + " " + note)
    df = pd.DataFrame(dict(
        entry_id=["EV%02d" % i for i in raw["id"]], company=raw["brand"], market=raw["market"],
        segment="all", arm="na", channel=raw["event_type"], launch_date=launch, as_of=launch,
        window_start=launch, window_end=launch + pd.Timedelta(days=1), concept_id=raw["id"],
        concept_text=text, n=1, y=(raw["label"] == "hit").astype(int)))
    out = prepare(df)
    out["baseline_type"] = raw["baseline_type"].to_numpy()
    out["lift"] = raw["outcome_value"].str.extract(r"([+-]\d+(?:\.\d+)?)%")[0].astype(float).to_numpy()
    out["year"] = launch.dt.year.to_numpy()
    return out


def oof(df, key, calibrate):
    """Leave-one-<key>-out predictions."""
    res = {}
    for name, cls in FACTORIES.items():
        p = np.full(len(df), np.nan)
        for g in df[key].unique():
            te = (df[key] == g).to_numpy()
            tr = df[~te]
            if tr["y"].nunique() < 2 and name != "R0":
                p[te] = tr["y"].mean()  # nothing to learn from: single-class training set
                continue
            m = cls()
            m = Calibrated(m) if calibrate else m
            m.fit(tr)
            p[te] = m.predict(df[te])
        res[name + ("+cal" if calibrate else "")] = p
    return res


def table(df, preds):
    y = df["y"].to_numpy()
    rows = {}
    for name, p in preds.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        auc = roc_auc_score(y, p) if len(set(p)) > 1 else 0.5
        sp = {}
        for b in ["prior_week", "prior_day", "30_days_before", "month_over_month"]:
            m = ((df["baseline_type"] == b) & df["lift"].notna()).to_numpy()
            if m.sum() >= 4 and len(set(p[m])) > 1:
                sp[b] = spearmanr(p[m], df["lift"][m]).statistic
        rows[name] = dict(
            log_loss=float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            brier=float(((p - y) ** 2).mean()), auc_hit_vs_miss=float(auc),
            **{"rho_" + k: v for k, v in sp.items()})
    return pd.DataFrame(rows).T


def forward_check(df):
    """Train only on earlier years: how many misses could a model ever have seen?"""
    out = []
    for yr in sorted(df["year"].unique()):
        past = df[df["year"] < yr]
        out.append((int(yr), int((df["year"] == yr).sum()), int(len(past)),
                    int((past["y"] == 0).sum()), int((df[df["year"] == yr]["y"] == 0).sum())))
    return pd.DataFrame(out, columns=["test_year", "test_rows", "train_rows_before", "train_misses_before", "test_misses"])


def main(path):
    df = to_rows(path)
    pd.set_option("display.width", 200)
    print(f"PROXY RUN: {len(df)} events, {int((df.y == 0).sum())} non-hits, "
          f"{int(df.y.sum())} hits. Not for model selection.\n")
    print("Always-predict-hit accuracy:", round(df.y.mean(), 3), "\n")
    print("Forward-in-time availability of misses:\n", forward_check(df).to_string(index=False), "\n")
    for key, label in [("entry_id", "Leave-one-EVENT-out (optimistic: other events of the same game stay in training)"),
                       ("year", "Leave-one-YEAR-out (uses future years: not deployable)")]:
        preds = {**oof(df, key, False), **oof(df, key, True)}
        print(label)
        print(table(df, preds).round(3).to_string(), "\n")


if __name__ == "__main__":
    main(sys.argv[1])
