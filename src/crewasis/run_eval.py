"""Evaluate all models under the same folds, weights, calibration and metrics.

    PYTHONPATH=src python -m crewasis.run_eval --synthetic
    PYTHONPATH=src python -m crewasis.run_eval --csv data/rows.csv

Each model is reported raw and after the shared calibration step. Candidates C and D run only
with --mock-llm (plumbing check); a real backend must be passed in code.
"""
import argparse

import numpy as np
import pandas as pd

from . import metrics
from .calibration import Calibrated
from .candidates import ATextRegression, BRetrievalGBM, CRespondentLLM, DPersonaLLM
from .llm import MockLLM
from .models import R0HistoricalMean, R1StructuredLogit, R2EmbeddingPCALogit
from .schema import load_rows
from .splits import group_kfold
from .synthetic import make_synthetic


def default_factories(llm=None, respondents=None, personas=None):
    f = {
        "R0": lambda: R0HistoricalMean(),
        "R1": lambda: R1StructuredLogit(),
        "R2": lambda: R2EmbeddingPCALogit(),
        "A": lambda: ATextRegression(),
        "B": lambda: BRetrievalGBM(),
    }
    if llm is not None:
        f["C"] = lambda: CRespondentLLM(llm, respondents)
        f["D"] = lambda: DPersonaLLM(llm, personas)
    return f


def evaluate(df, factories, folds, calibrate=True):
    """Pooled out-of-fold predictions for every model; returns (metric table, predictions)."""
    preds = {}
    variants = [(k, False) for k in factories]
    if calibrate:
        variants += [(k, True) for k in factories]
    for key, cal in variants:
        p = np.full(len(df), np.nan)
        for tr, te in folds:
            model = factories[key]()
            if cal:
                model = Calibrated(model)
            model.fit(df.iloc[tr])
            p[te] = model.predict(df.iloc[te])
        preds[f"{key}{'+cal' if cal else ''}"] = p
    rows = {name: metrics.summarize(df, p) for name, p in preds.items()}
    return pd.DataFrame(rows).T, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--mock-llm", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    if a.synthetic:
        df = make_synthetic()
        print("SYNTHETIC DATA: plumbing check only, not evidence about any model.")
    elif a.csv:
        df = load_rows(a.csv)
    else:
        ap.error("pass --csv or --synthetic")
    llm = respondents = personas = None
    if a.mock_llm:
        llm = MockLLM()
        segs = df["segment"].unique()
        respondents = {s: [f"{s} shopper, age and habits unspecified"] for s in segs}
        personas = {s: f"typical {s} shopper" for s in segs}
        print("MOCK LLM: C and D numbers are meaningless.")
    table, _ = evaluate(df, default_factories(llm, respondents, personas),
                        group_kfold(df, k=a.folds))
    pd.set_option("display.width", 200)
    print(table.round(5).to_string())


if __name__ == "__main__":
    main()
