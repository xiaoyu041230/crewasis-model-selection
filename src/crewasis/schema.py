"""Row schema shared by all models.

One row = concept x company x market x segment x arm x channel x window.
n = exposures counted at impression delivery; y = purchases within 14 days; r = y / n.
Only launch-time inputs may be used as features (as_of <= launch_date).
"""
import numpy as np
import pandas as pd

KEY_COLS = ["entry_id", "company", "market", "segment", "arm", "channel"]
DATE_COLS = ["launch_date", "as_of", "window_start", "window_end"]
REQUIRED = KEY_COLS + DATE_COLS + ["concept_id", "concept_text", "n", "y"]
OPTIONAL = ["concept_image"]  # path to creative image; optional by agreement
STRUCT_COLS = ["company", "market", "segment", "arm", "channel"]
LABEL_LAG_DAYS = 14  # a row's label is known 14 days after window_end


def load_rows(path):
    df = pd.read_csv(path)
    return prepare(df)


def prepare(df):
    df = df.copy()
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c])
    df["r"] = df["y"] / df["n"]
    validate(df)
    return df.reset_index(drop=True)


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if (df["n"] <= 0).any():
        raise ValueError("n must be > 0")
    if ((df["y"] < 0) | (df["y"] > df["n"])).any():
        raise ValueError("need 0 <= y <= n")
    leaked = df["as_of"] > df["launch_date"]
    if leaked.any():
        raise ValueError(f"{int(leaked.sum())} rows have as_of after launch_date (leakage)")
    return True


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def smoothed_logit_rate(df):
    """logit of (y+0.5)/(n+1): finite even when y == 0."""
    return logit((df["y"].to_numpy() + 0.5) / (df["n"].to_numpy() + 1.0))
