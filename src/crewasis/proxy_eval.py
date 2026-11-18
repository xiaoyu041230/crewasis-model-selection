"""Proxy screen following docs/proxy-protocol.md. PROXY ONLY, NOT FOR MODEL SELECTION.

Each eligible event becomes one row with n=1 and y=1 if the reported lift is +10% or more,
else y=0. Inputs are launch-time only (brand, category, event type, market, year, creative or
pre-event note). The reported lift is never an input.

    PYTHONPATH=src python3 -m crewasis.proxy_eval docs/proxy-event-list.csv
"""
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .candidates import ATextRegression, BRetrievalGBM
from .models import R0HistoricalMean, R1StructuredLogit, R2EmbeddingPCALogit
from .schema import prepare

HIT_THRESHOLD = 10.0
COMPARABLE = ["prior_day", "prior_week", "30_days_before", "month_over_month"]
MIN_TRAIN_ROWS, MIN_TRAIN_NONHITS = 10, 3
MIN_YEARS, MIN_NONHITS = 3, 20
N_BOOT = 2000
FACTORIES = {"R0": R0HistoricalMean, "R1": R1StructuredLogit, "R2": R2EmbeddingPCALogit,
             "A": ATextRegression, "B": BRetrievalGBM}
_PCT = re.compile(r"([+-]\d+(?:\.\d+)?)\s*%")


def load_events(path):
    raw = pd.read_csv(path)
    raw["lift"] = raw["outcome_value"].astype(str).str.extract(_PCT)[0].astype(float)
    base = raw["baseline_type"].astype(str).str.split(r"[ (:]").str[0]
    raw["baseline_norm"] = np.where(base.isin(COMPARABLE), base, "other")
    metric_ok = raw["outcome_metric"].str.contains("download|install|rank", case=False, regex=True)
    metric_ok &= ~raw["outcome_metric"].str.contains("revenue|DAU|spend|traffic|players|sign-up", case=False, regex=True) \
        | raw["outcome_metric"].str.contains("download|install", case=False, regex=True)
    raw["eligible"] = ((raw["check"].str.startswith("Read")) & metric_ok
                       & (raw["baseline_norm"] != "other") & raw["lift"].notna())
    return raw


def to_rows(raw):
    e = raw[raw["eligible"]].reset_index(drop=True)
    start = e["window"].astype(str).str.split(" to ").str[0].str.strip()
    start = start.where(start.str.len() != 7, start + "-01")
    launch = pd.to_datetime(start)
    note = e["launch_time_info"].fillna("")
    note = note.where(~note.str.contains("not collected|none stated|not stated", case=False), "")
    text = (e["category"] + " " + e["event_type"].str.replace("_", " ") + " market "
            + e["market"].str.split().str[0] + " year " + launch.dt.year.astype(str) + " " + note)
    df = pd.DataFrame(dict(
        entry_id=["EV%03d" % i for i in e["id"]], company=e["brand"], market=e["market"],
        segment="all", arm="na", channel=e["event_type"], launch_date=launch, as_of=launch,
        window_start=launch, window_end=launch + pd.Timedelta(days=1), concept_id=e["id"],
        concept_text=text, n=1, y=(e["lift"] >= HIT_THRESHOLD).astype(int)))
    out = prepare(df)
    out["lift"] = e["lift"].to_numpy()
    out["baseline_norm"] = e["baseline_norm"].to_numpy()
    out["year"] = launch.dt.year.to_numpy()
    out["cluster"] = launch.dt.strftime("%Y-%m").to_numpy() + "|" + e["event_type"].to_numpy()
    return out


def rolling_origin(df):
    """Train on earlier years, test on the next. Returns preds frame and the scoring log."""
    preds, log = [], []
    for yr in sorted(df["year"].unique()):
        tr, te = df[df["year"] < yr], df[df["year"] == yr]
        ok = len(tr) >= MIN_TRAIN_ROWS and int((tr["y"] == 0).sum()) >= MIN_TRAIN_NONHITS
        log.append(dict(test_year=int(yr), test_rows=len(te), test_nonhits=int((te["y"] == 0).sum()),
                        train_rows=len(tr), train_nonhits=int((tr["y"] == 0).sum()), scored=ok))
        if not ok:
            continue
        out = te[["entry_id", "y", "lift", "baseline_norm", "cluster", "year"]].copy()
        for name, cls in FACTORIES.items():
            out[name] = cls().fit(tr).predict(te)
        preds.append(out)
    return (pd.concat(preds) if preds else pd.DataFrame()), pd.DataFrame(log)


def loss_vectors(P):
    y = P["y"].to_numpy()
    L = {}
    for m in FACTORIES:
        p = np.clip(P[m].to_numpy(), 1e-6, 1 - 1e-6)
        L[m] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return L


def cluster_bootstrap(P, L, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.where(P["cluster"].to_numpy() == c)[0] for c in P["cluster"].unique()]
    draws = np.empty((N_BOOT, len(FACTORIES)))
    names = list(FACTORIES)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        draws[b] = [L[m][idx].mean() for m in names]
    return names, draws


def screen(P):
    L = loss_vectors(P)
    names, draws = cluster_bootstrap(P, L)
    point = {m: float(L[m].mean()) for m in names}
    best = min(point, key=point.get)
    rows = {}
    y = P["y"].to_numpy()
    for j, m in enumerate(names):
        p = np.clip(P[m].to_numpy(), 1e-6, 1 - 1e-6)
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        rows[m] = dict(log_loss=point[m], ll_lo=lo, ll_hi=hi, brier=float(((p - y) ** 2).mean()),
                       auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) and len(set(p)) > 1 else np.nan)
    diffs = {}
    jb = names.index(best)
    for j, m in enumerate(names):
        if m == best:
            continue
        d = draws[:, jb] - draws[:, j]  # best minus other; negative favours best
        diffs[m] = (float(point[best] - point[m]), *np.percentile(d, [2.5, 97.5]))
    n_years = P["year"].nunique()
    n_non = int((y == 0).sum())
    if n_years < MIN_YEARS or n_non < MIN_NONHITS:
        verdict = (f"INCONCLUSIVE: {n_years} scored year(s) (need {MIN_YEARS}) and {n_non} scored "
                   f"non-hits (need {MIN_NONHITS}).")
    elif all(v[2] < 0 for v in diffs.values()):
        verdict = f"PROXY WINNER: {best} (interval excludes zero against every other model)."
    else:
        tied = [m for m, v in diffs.items() if v[2] >= 0]
        verdict = f"NO WINNER. Shortlist: {best} + {', '.join(tied)}."
    return pd.DataFrame(rows).T, diffs, best, verdict


def spearman_groups(P):
    out = []
    for b in COMPARABLE:
        g = P[P["baseline_norm"] == b]
        if len(g) < 8:
            continue
        for m in FACTORIES:
            if len(set(g[m])) > 1:
                out.append((b, m, len(g), float(spearmanr(g[m], g["lift"]).statistic)))
    return pd.DataFrame(out, columns=["baseline", "model", "n", "spearman"])


def main(path):
    pd.set_option("display.width", 220)
    raw = load_events(path)
    df = to_rows(raw)
    print(f"PROXY SCREEN. {len(raw)} events listed, {len(df)} eligible under the protocol; "
          f"{int(df.y.sum())} hits (lift >= +{HIT_THRESHOLD:.0f}%), {int((df.y == 0).sum())} non-hits.")
    print("Not for model selection. C and D not run (no real LLM). Models A and B are offline stand-ins.\n")
    print("Eligibility by baseline:", df["baseline_norm"].value_counts().to_dict())
    print("Always-predict-hit accuracy (all eligible):", round(df.y.mean(), 3), "\n")
    P, log = rolling_origin(df)
    print("Rolling-origin years:\n", log.to_string(index=False), "\n")
    if P.empty:
        print("No test year satisfied the training minimums. INCONCLUSIVE.")
        return
    table, diffs, best, verdict = screen(P)
    print(f"Pooled test rows: {len(P)}, non-hits: {int((P.y == 0).sum())}, scored years: {P.year.nunique()}")
    print(table.round(3).to_string(), "\n")
    print(f"Best by log loss: {best}. Paired difference (best minus other), 95% cluster-bootstrap interval:")
    for m, (d, lo, hi) in diffs.items():
        print(f"  {best} - {m}: {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    print("\nVERDICT:", verdict, "\n")
    sp = spearman_groups(P)
    print("Spearman (predicted hit probability vs reported lift), groups with >= 8 rows:\n",
          sp.round(3).to_string(index=False) if len(sp) else "none")


if __name__ == "__main__":
    main(sys.argv[1])
