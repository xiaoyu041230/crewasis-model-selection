import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crewasis import metrics  # noqa: E402
from crewasis.llm import MockLLM, parse_probability  # noqa: E402
from crewasis.run_eval import default_factories, evaluate  # noqa: E402
from crewasis.schema import prepare, validate  # noqa: E402
from crewasis.splits import group_kfold, time_split  # noqa: E402
from crewasis.synthetic import make_synthetic  # noqa: E402


class SchemaTests(unittest.TestCase):
    def test_rejects_post_launch_as_of(self):
        df = make_synthetic(n_entries=4)
        bad = df.copy()
        bad.loc[0, "as_of"] = bad.loc[0, "launch_date"] + pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            validate(bad)

    def test_rejects_y_above_n(self):
        df = make_synthetic(n_entries=4)
        bad = df.copy()
        bad.loc[0, "y"] = bad.loc[0, "n"] + 1
        with self.assertRaises(ValueError):
            prepare(bad.drop(columns="r"))


class MetricTests(unittest.TestCase):
    def test_perfect_prediction_has_zero_model_part(self):
        y, n = np.array([10, 40]), np.array([1000, 2000])
        p = y / n
        self.assertAlmostEqual(metrics.brier_model_part(y, n, p), 0.0)
        self.assertAlmostEqual(metrics.mae_pp(y, n, p), 0.0)

    def test_mae_pp_units(self):
        y, n = np.array([10]), np.array([1000])  # r = 1%
        self.assertAlmostEqual(metrics.mae_pp(y, n, np.array([0.02])), 1.0, places=6)

    def test_pairwise_skips_unorderable(self):
        df = pd.DataFrame(dict(entry_id=["a"] * 3, segment="s", channel="c",
                               window_start=0, n=[100, 100, 100000], y=[2, 3, 10000]))
        out = metrics.pairwise(df, np.array([0.02, 0.03, 0.10]))
        self.assertEqual(out["pairs_unorderable"], 1)  # first two (2% vs 3%, n=100) not separable
        self.assertEqual(out["pairs_scored"], 2)
        self.assertEqual(out["pair_acc_equal"], 1.0)


class SplitTests(unittest.TestCase):
    def test_entries_never_split(self):
        df = make_synthetic(n_entries=12)
        for tr, te in group_kfold(df, k=4):
            self.assertFalse(set(df.iloc[tr]["entry_id"]) & set(df.iloc[te]["entry_id"]))

    def test_time_split_respects_label_lag(self):
        df = make_synthetic(n_entries=10)
        cutoff = df["launch_date"].sort_values().iloc[len(df) // 2]
        tr, te = time_split(df, cutoff)
        lag_ok = df.iloc[tr]["window_end"] + pd.Timedelta(days=14) <= cutoff
        self.assertTrue(lag_ok.all())
        self.assertTrue((df.iloc[te]["launch_date"] >= cutoff).all())


class LLMTests(unittest.TestCase):
    def test_parse_probability(self):
        self.assertAlmostEqual(parse_probability("0.012"), 0.012)
        self.assertAlmostEqual(parse_probability("1.2%"), 0.012)
        self.assertAlmostEqual(parse_probability("about 3 percent"), 0.03)
        self.assertIsNone(parse_probability("no idea"))


class PipelineSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = make_synthetic(n_entries=30, seed=1)
        segs = cls.df["segment"].unique()
        cls.factories = default_factories(
            MockLLM(), {s: [f"{s} shopper"] for s in segs}, {s: f"{s} persona" for s in segs})
        cls.table, cls.preds = evaluate(cls.df, cls.factories, group_kfold(cls.df, k=3))

    def test_all_models_give_valid_probabilities(self):
        for name, p in self.preds.items():
            self.assertFalse(np.isnan(p).any(), name)
            self.assertTrue(((p > 0) & (p < 1)).all(), name)

    def test_raw_and_calibrated_reported_for_every_model(self):
        for k in ["R0", "R1", "R2", "A", "B", "C", "D"]:
            self.assertIn(k, self.table.index)
            self.assertIn(k + "+cal", self.table.index)

    def test_learned_models_beat_historical_mean_on_synthetic(self):
        base = self.table.loc["R0", "log_loss"]
        self.assertLess(self.table.loc["A", "log_loss"], base)
        self.assertLess(self.table.loc["B", "log_loss"], base)


if __name__ == "__main__":
    unittest.main()
