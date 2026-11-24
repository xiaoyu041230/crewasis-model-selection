"""Evaluate the neural challenger or rerun the original candidate comparison."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .__main__ import cli as neural_cli
from .demo import generate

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
    ap.add_argument("--legacy", action="store_true", help="run the original candidate comparison")
    for name in ("train", "validation", "test", "output"):
        ap.add_argument(f"--{name}", help="neural split path or output checkpoint")
    ap.add_argument("--holdout", choices=("concept", "company", "entry", "market", "time"), default="entry")
    ap.add_argument("--steps", type=int, help="maximum optimizer steps per member")
    ap.add_argument("--seeds", type=int, default=5, help="number of neural ensemble members")
    a = ap.parse_args()
    if a.csv or a.legacy or a.mock_llm:
        if any((a.train, a.validation, a.test, a.output)) or bool(a.csv) == a.synthetic:
            ap.error("legacy evaluation requires exactly one of --csv or --synthetic")
        return legacy_main(a)

    def run_neural(train, validation, test, output, steps):
        return neural_cli([
            "train", "--train", str(train), "--validation", str(validation),
            "--test", str(test), "--output", str(output), "--holdout", a.holdout,
            "--steps", str(steps), "--seeds", str(a.seeds),
        ])

    if a.synthetic:
        if any((a.train, a.validation, a.test)):
            ap.error("--synthetic already supplies all three splits")
        if a.holdout not in ("concept", "entry"):
            ap.error("synthetic splits support concept and entry holdouts")
        with TemporaryDirectory(prefix="crewasis-eval-") as temporary:
            path = Path(temporary)
            generate(path)
            print("Synthetic data for pipeline verification only.", file=sys.stderr)
            return run_neural(path / "train.jsonl", path / "validation.jsonl", path / "test.jsonl",
                              a.output or path / "model.npz", 25 if a.steps is None else a.steps)
    if not all((a.train, a.validation, a.test, a.output)):
        ap.error("pass --synthetic or supply --train, --validation, --test, and --output")
    return run_neural(a.train, a.validation, a.test, a.output, 200 if a.steps is None else a.steps)


def legacy_main(a):
    if a.synthetic:
        df = make_synthetic()
        print("SYNTHETIC DATA: plumbing check only, not evidence about any model.")
    elif a.csv:
        df = load_rows(a.csv)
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
    raise SystemExit(main())
