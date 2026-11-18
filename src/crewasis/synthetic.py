"""Synthetic data with a known hidden structure. For plumbing tests ONLY, not evidence."""
import numpy as np
import pandas as pd

from .schema import prepare, sigmoid

WORDS = ["bold", "calm", "funny", "luxury", "discount", "family", "sport", "tech", "green",
         "retro", "minimal", "celebrity", "story", "price", "new", "classic", "playful", "urgent"]
COMPANIES = ["acme", "bolt", "cora", "dune"]
MARKETS = ["US", "UK", "DE"]
SEGMENTS = ["young", "family", "senior"]
CHANNELS = ["video", "social", "display"]
ARMS = ["test", "control"]


def make_synthetic(n_entries=40, concepts_per_entry=3, seed=0):
    rng = np.random.default_rng(seed)
    word_eff = dict(zip(WORDS, rng.normal(0, 0.6, len(WORDS))))
    comp_eff = dict(zip(COMPANIES, rng.normal(0, 0.3, len(COMPANIES))))
    mkt_eff = dict(zip(MARKETS, rng.normal(0, 0.3, len(MARKETS))))
    seg_eff = dict(zip(SEGMENTS, rng.normal(0, 0.3, len(SEGMENTS))))
    ch_eff = dict(zip(CHANNELS, rng.normal(0, 0.2, len(CHANNELS))))
    rows = []
    start = pd.Timestamp("2025-01-01")
    for e in range(n_entries):
        comp, mkt = rng.choice(COMPANIES), rng.choice(MARKETS)
        launch = start + pd.Timedelta(days=int(e * 7))
        for c in range(concepts_per_entry):
            words = list(rng.choice(WORDS, size=4, replace=False))
            for seg in SEGMENTS:
                ch = rng.choice(CHANNELS)
                z = (-5.0 + sum(word_eff[w] for w in words) + comp_eff[comp] + mkt_eff[mkt]
                     + seg_eff[seg] + ch_eff[ch] + rng.normal(0, 0.15))
                n = int(np.exp(rng.normal(10.5, 0.7)))
                y = int(rng.binomial(n, sigmoid(z)))
                rows.append(dict(
                    entry_id=f"E{e:03d}", company=comp, market=mkt, segment=seg,
                    arm=rng.choice(ARMS), channel=ch, launch_date=launch, as_of=launch,
                    window_start=launch, window_end=launch + pd.Timedelta(days=14),
                    concept_id=f"E{e:03d}-C{c}", concept_text=" ".join(words), n=n, y=y))
    return prepare(pd.DataFrame(rows))
