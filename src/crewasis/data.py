"""Pre-launch input validation and train-only feature encoding."""

from datetime import date

import numpy as np


# The layout derives from the fields and vocabulary, including individual flags.
GROUPS = {
    "consumer": {
        "segment_id": ("cat",), "need_profile": ("vec", 2),
        "concept_attr": ("vec", 3), "price_sensitivity": ("mean",),
        "segment_budget_index": ("num",),
    },
    "company": {
        "category": ("cat",), "positioning_vector": ("vec", 3),
        "portfolio_breadth": ("log",), "origin": ("cat",), "scale_proxy": ("num",),
    },
    "market": {
        "language": ("cat",), "region": ("cat",), "demand_index": ("num",),
        "competition_hhi": ("num",), "competitor_price_median": ("num",),
        "competitor_price_iqr": ("num",), "channel_mix": ("mix", 3),
        "purchasing_power_index": ("num",), "ad_cost_index": ("num",),
    },
    "relation": {
        "local_awareness": ("rate",), "local_trust": ("rate",),
        "channel_coverage": ("rate",), "tenure_months": ("log",),
        "existing_customer_share": ("rate",),
    },
    "strategy": {
        "rel_price_comp": ("num",), "rel_price_own": ("num",),
        "localization_score": ("rate",), "plan_channel_mix": ("mix", 3),
        "plan_freq": ("log",), "plan_reach": ("rate",),
    },
}
RELATION_FIELDS = tuple(GROUPS["relation"])


def flatten(row):
    for key in ("company_id", "market_id", "segment_id", "concept_id", "entry_id"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"{key} must be a nonempty string")
    launch = date.fromisoformat(row["launch_date"])
    consumer = {**row["consumer"], "segment_id": row["segment_id"]}
    blocks = {**row, "consumer": consumer}
    strategy = dict(row["strategy"])
    market = row["market"]
    price = strategy["launch_price"]
    if market.get("as_of") and date.fromisoformat(market["as_of"]) > launch:
        raise ValueError("Market snapshot is newer than launch")
    median = market.get("competitor_price_median")
    if not np.isfinite(price) or price <= 0:
        raise ValueError("launch_price must be positive")
    if median is not None and (not np.isfinite(median) or median <= 0):
        raise ValueError("competitor_price_median must be positive")
    strategy["rel_price_comp"] = None if median is None else (price - median) / median
    blocks["strategy"] = strategy

    candidates = []
    for record in row.get("relations", []):
        if (record["company_id"], record["market_id"]) != (
            row["company_id"], row["market_id"]
        ):
            raise ValueError("Relation company/market does not match entry")
        segment = record.get("segment_id")
        if segment not in (None, row["segment_id"]):
            continue
        if not all(record.get(key) for key in ("as_of", "measurement_date", "measurement_source")):
            continue
        as_of = date.fromisoformat(record["as_of"])
        measured = date.fromisoformat(record["measurement_date"])
        if as_of <= launch and measured <= launch:
            candidates.append((segment is not None, as_of, measured, record))
    candidates.sort(key=lambda candidate: candidate[:3], reverse=True)
    if len(candidates) > 1 and candidates[0][:3] == candidates[1][:3]:
        if candidates[0][3] != candidates[1][3]:
            raise ValueError("Conflicting relation measurements at the same date")
    relation = candidates[0][3] if candidates else {}
    scenario = row.get("scenario", {})
    if not isinstance(scenario, dict) or set(scenario) - set(RELATION_FIELDS):
        raise ValueError("Scenario must contain only supported relation fields")
    if any(value is None for value in scenario.values()):
        raise ValueError("Scenario values must be explicit")
    blocks["relation"] = {**relation, **scenario}

    if not row["company"].get("category"):
        raise ValueError("Company category is required")
    for field in ("concept_attr",):
        if consumer.get(field) is None:
            raise ValueError(f"{field} is required")
    for field in ("plan_channel_mix", "plan_freq"):
        if strategy.get(field) is None:
            raise ValueError(f"{field} is required")

    if not isinstance(row["encoder_version"], str) or not row["encoder_version"]:
        raise ValueError("encoder_version must be a nonempty string")
    embedding = np.asarray(row["text_embedding"], dtype=float)
    if embedding.ndim != 1 or not embedding.size or not np.isfinite(embedding).all():
        raise ValueError("Expected a finite one-dimensional frozen embedding")
    norm = np.linalg.norm(embedding)
    embedding = embedding / norm if norm else embedding

    values = {}
    for group, fields in GROUPS.items():
        for field, spec in fields.items():
            value = blocks[group].get(field)
            if value is not None:
                value = validate_value(field, spec, value)
            values[field] = value
    diagnostics = {
        "relation_as_of": relation.get("as_of"),
        "relation_source": relation.get("measurement_source"),
        "relation_market_fallback": bool(relation and relation.get("segment_id") is None),
        "relative_price_missing": median is None,
        "zero_text_embedding": not bool(norm),
    }
    return embedding, values, diagnostics


def validate_value(field, spec, value):
    kind = spec[0]
    if kind == "cat":
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} must be a nonempty string")
        if field == "origin" and value not in {"local", "foreign", "hybrid"}:
            raise ValueError("Invalid company origin")
        return value
    data = np.asarray(value, dtype=float)
    expected = (spec[1],) if kind in ("vec", "mix") else ()
    if data.shape != expected or not np.isfinite(data).all():
        raise ValueError(f"Invalid shape or nonfinite value for {field}")
    if kind in ("vec", "mix", "rate") and ((data < 0) | (data > 1)).any():
        raise ValueError(f"{field} must be in [0, 1]")
    if kind == "mix" and not np.isclose(data.sum(), 1, atol=1e-6, rtol=0):
        raise ValueError(f"{field} must sum to one")
    if kind == "log" and data < 0:
        raise ValueError(f"{field} must be nonnegative")
    if expected:
        return data
    return float(np.log1p(data) if kind == "log" else data)


def fit_encoder(rows):
    parsed = [flatten(row) for row in rows]
    encoder = {
        "embedding_dim": len(parsed[0][0]),
        "encoder_version": rows[0]["encoder_version"],
        "fields": {},
        "attribute_profiles": sorted({tuple(values["concept_attr"]) for _, values, _ in parsed}),
    }
    for fields in GROUPS.values():
        for field, spec in fields.items():
            kind = spec[0]
            observed = [values[field] for _, values, _ in parsed if values[field] is not None]
            if kind == "cat":
                encoder["fields"][field] = sorted(set(observed) | ({"hybrid"} if field == "origin" else set()))
            elif kind in ("num", "mean", "log"):
                encoder["fields"][field] = [float(np.mean(observed)), float(np.std(observed)) or 1.0] if observed else [0.0, 1.0]
    return encoder


def transform(rows, encoder, groups):
    matrix, slices, diagnostics = [], {}, []
    for row in rows:
        embedding, values, info = flatten(row)
        if len(embedding) != encoder["embedding_dim"] or row["encoder_version"] != encoder["encoder_version"]:
            raise ValueError("Embedding dimension or encoder version mismatch")
        features = list(embedding)
        info["missing_features"] = []
        info["unseen_categories"] = []
        info["attribute_extrapolation"] = tuple(values["concept_attr"]) not in {
            tuple(profile) for profile in encoder["attribute_profiles"]
        }
        for group in groups:
            for name, spec in GROUPS[group].items():
                start = len(features)
                value = values[name]
                kind = spec[0]
                missing = value is None
                unseen = False
                if kind == "cat":
                    vocabulary = encoder["fields"][name]
                    unseen = not missing and value not in vocabulary
                    choice = "hybrid" if missing and name == "origin" else value
                    encoded = [float(choice == category) for category in vocabulary]
                elif kind in ("vec", "mix"):
                    encoded = [0.0] * spec[1] if missing else list(value)
                elif kind in ("num", "mean", "log"):
                    mean, std = encoder["fields"][name]
                    imputed = mean if kind == "mean" else 0.0
                    encoded = [((imputed if missing else value) - mean) / std]
                else:
                    encoded = [0.0 if missing else value]
                features.extend(encoded)
                slices[name] = list(range(start, len(features)))
                features.append(float(missing or unseen))
                if missing:
                    info["missing_features"].append(name)
                if unseen:
                    info["unseen_categories"].append(name)
        matrix.append(features)
        diagnostics.append(info)
    return np.asarray(matrix), slices, diagnostics


def counts(rows):
    y, n = [], []
    for row in rows:
        if row.get("scenario"):
            raise ValueError("Scenario assumptions cannot be used as training observations")
        if row.get("unit") != "exposure":
            raise ValueError("This model requires per-exposure labels")
        days = row.get("attribution_window_days")
        if type(days) is not int or not 1 <= days <= 14:
            raise ValueError("Attribution window must be an integer between 1 and 14")
        if row.get("window_complete") is not True or row.get("randomization_valid") is False:
            raise ValueError("Incomplete window or broken randomization")
        launch = date.fromisoformat(row["launch_date"])
        start = date.fromisoformat(row["window_start"])
        end = date.fromisoformat(row["window_end"])
        if not launch <= start <= end:
            raise ValueError("Require launch_date <= window_start <= window_end")
        purchases, exposures = row["n_conversions"], row["n_exposures"]
        if type(purchases) is not int or type(exposures) is not int or not 0 <= purchases <= exposures or exposures <= 0:
            raise ValueError("Require integer counts satisfying 0 <= conversions <= exposures")
        y.append(purchases)
        n.append(exposures)
    return np.asarray(y, dtype=float), np.asarray(n, dtype=float)
