"""Generate a deterministic synthetic wiring fixture."""

from copy import deepcopy
import json

import numpy as np


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for event in range(24):
        company, market = f"company-{event % 4}", f"market-{(event // 4) % 3}"
        awareness = round(float(rng.uniform(0.1, 0.8)), 3)
        relation = {
            "company_id": company, "market_id": market, "as_of": "2025-01-01",
            "measurement_date": "2025-01-01", "measurement_source": "synthetic fixture",
            "local_awareness": awareness, "local_trust": 0.45, "channel_coverage": 0.35,
            "tenure_months": event % 5,
        }
        for arm in range(2):
            embedding = rng.normal(size=32).tolist()
            for segment in range(2):
                rate = 0.004 + awareness * 0.01 + arm * 0.002 - segment * 0.002
                rows.append({
                    "company_id": company, "market_id": market, "segment_id": str(segment),
                    "concept_id": f"concept-{event}-{arm}", "entry_id": f"entry-{event}",
                    "experiment_id": f"experiment-{event}", "arm": str(arm), "channel": "feed",
                    "launch_date": "2025-02-01", "window_start": "2025-02-01", "window_end": "2025-02-15",
                    "encoder_version": "synthetic-fixture-v1", "text_embedding": embedding,
                    "company": {"category": "demo", "origin": "local" if event % 2 else "foreign",
                                "positioning_vector": [0.2, 0.3, 0.5], "portfolio_breadth": 10 + event % 4},
                    "market": {"language": "en", "region": "demo", "demand_index": 1.1,
                               "competition_hhi": 0.42, "competitor_price_median": 18,
                               "competitor_price_iqr": 4, "purchasing_power_index": 0.9,
                               "channel_mix": [0.5, 0.3, 0.2]},
                    "consumer": {"need_profile": [0.2, 0.7], "concept_attr": [0, arm, 1],
                                 "price_sensitivity": 0.5, "segment_budget_index": 1 + segment},
                    "relations": [relation],
                    "strategy": {"launch_price": 20 + arm, "localization_score": 0.6,
                                 "plan_channel_mix": [0.2, 0.3, 0.5], "plan_freq": 4.2},
                    "unit": "exposure", "attribution_window_days": 14, "window_complete": True,
                    "n_exposures": 2500, "n_conversions": int(rng.binomial(2500, rate)),
                })
    options = deepcopy(rows[-4:])
    for index, option in enumerate(options):
        option["option"] = "A" if index < 2 else "B"
        option["segment_share"] = 0.5
        for key in ("n_conversions", "n_exposures", "window_complete"):
            option.pop(key)
    outputs = {"train": rows[:64], "validation": rows[64:80], "test": rows[80:], "options": options}
    for name, subset in outputs.items():
        with (directory / f"{name}.jsonl").open("x") as handle:
            handle.writelines(json.dumps(row, sort_keys=True) + "\n" for row in subset)
    return {name: len(subset) for name, subset in outputs.items()}
