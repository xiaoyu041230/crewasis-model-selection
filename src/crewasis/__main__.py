"""Train, evaluate, and score the entry-response challenger."""

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import scipy
from scipy.special import expit

from . import metrics as shared_metrics
from .data import GROUPS, counts, fit_encoder, transform
from .model import Network, fit_member, interaction_indices, probabilities


HOLDOUTS = {
    "concept": "concept_id", "company": "company_id", "entry": "entry_id",
    "market": "market_id", "time": "launch_date",
}


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def audit_splits(parts, holdout):
    keys = {"entry_id", "experiment_id"}
    if holdout != "time":
        keys.add(HOLDOUTS[holdout])
    seen = {key: set() for key in keys}
    previous = []
    previous_embeddings = {}
    attribution_windows = set()
    for rows in parts:
        for key in keys:
            identifiers = {row[key] for row in rows}
            if key == "experiment_id":
                identifiers.discard(None)
            if seen[key] & identifiers:
                raise ValueError(f"{key} leaks across splits")
            seen[key].update(identifiers)
        attribution_windows.update(row["attribution_window_days"] for row in rows)
        if holdout == "time" and previous:
            known_by = max(
                date.fromisoformat(row["window_end"]) + timedelta(days=row["attribution_window_days"])
                for row in previous
            )
            if known_by > min(date.fromisoformat(row["launch_date"]) for row in rows):
                raise ValueError("Temporal split starts before prior labels are available")
        profiles = {}
        for row in rows:
            profile = tuple(row["consumer"]["concept_attr"])
            vector = np.asarray(row["text_embedding"], dtype=float)
            norm = np.linalg.norm(vector)
            if norm:
                profiles.setdefault(profile, []).append(vector / norm)
        for profile, vectors in profiles.items():
            if profile in previous_embeddings:
                similarity = np.asarray(vectors) @ np.asarray(previous_embeddings[profile]).T
                if np.any(similarity > 0.95):
                    raise ValueError("Near-duplicate copy and attributes leak across splits")
            previous_embeddings.setdefault(profile, []).extend(vectors)
        previous.extend(rows)
    if len(attribution_windows) != 1:
        raise ValueError("Mixed attribution windows require separate models")


def revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def metrics(rows, r, y, n):
    r = np.clip(r, 1e-6, 1 - 1e-6)
    loss = -(y * np.log(r) + (n - y) * np.log1p(-r))
    brier = y * (1 - r) ** 2 + (n - y) * r ** 2
    ece = 0.0
    calibration = []
    for band in np.unique(np.minimum((r * 10).astype(int), 9)):
        selected = np.minimum((r * 10).astype(int), 9) == band
        count = n[selected].sum()
        predicted = np.dot(n[selected], r[selected]) / count
        observed = y[selected].sum() / count
        ece += count * abs(predicted - observed) / n.sum()
        calibration.append({"exposures": int(count), "observed": observed, "predicted": predicted})
    return {
        "log_loss": shared_metrics.log_loss(y, n, r),
        "brier": shared_metrics.brier(y, n, r),
        "brier_model_part": shared_metrics.brier_model_part(y, n, r),
        "mae_pp": shared_metrics.mae_pp(y, n, r),
        "ece": shared_metrics.ece(y, n, r),
        "fixed_bin_ece": ece, "calibration": calibration,
        "by_concept": {
            concept: {
                "log_loss": float(loss[indices].sum() / n[indices].sum()),
                "brier": float(brier[indices].sum() / n[indices].sum()),
            }
            for concept in sorted({row["concept_id"] for row in rows})
            for indices in [[i for i, row in enumerate(rows) if row["concept_id"] == concept]]
        },
    }


def train(args):
    train_rows, validation_rows, test_rows = map(read_rows, (args.train, args.validation, args.test))
    parts = train_rows, validation_rows, test_rows
    audit_splits(parts, args.holdout)
    groups = list(GROUPS)[:args.blocks]  # consumer, company, market, relation, strategy
    encoder = fit_encoder(train_rows)
    prepared = []
    for rows in parts:
        y, n = counts(rows)
        x, slices, _ = transform(rows, encoder, groups)
        prepared.append((x, y, n))
    training, validation, test = prepared
    pairs = interaction_indices(slices) if args.blocks == 5 and not args.plain else []
    net = Network(training[0].shape[1], pairs)
    pilot = fit_member(net, training, validation, 0, args.steps)
    x, y, n = training
    fitted = probabilities(net.forward(pilot[0], x)[0])
    # Screening statistic, using n_rows - 1 as a descriptive normalization.
    # The effective degrees of freedom of the penalized MLP are unknown.
    pearson = float(np.sum((y - n * fitted) ** 2 / (n * fitted * (1 - fitted))) / max(len(y) - 1, 1))
    beta = args.likelihood == "beta" or (
        args.likelihood == "auto" and len(y) >= 30 and pearson > 1.5
    )
    if beta:
        net = Network(x.shape[1], pairs, beta=True)
        members = [fit_member(net, training, validation, seed, args.steps) for seed in range(args.seeds)]
    else:
        members = [pilot] + [
            fit_member(net, training, validation, seed, args.steps) for seed in range(1, args.seeds)
        ]
    weights = np.asarray([theta for theta, _ in members])
    prediction = score_matrix(net, weights, test[0]).mean(axis=0)
    test_metrics = metrics(test_rows, prediction, test[1], test[2])
    metadata = {
        "format": 1, "status": "challenger", "encoder": encoder,
        "groups": groups, "pairs": pairs, "input_dim": x.shape[1], "beta": beta,
        "holdout": args.holdout,
        "test_groups": len({row[HOLDOUTS[args.holdout]] for row in test_rows}),
        "coverage_status": "not_evaluated", "test_metrics": test_metrics,
        "attribution_window_days": train_rows[0]["attribution_window_days"],
        "pearson_screen": pearson,
        "rho": [float(expit(-theta[-1])) for theta in weights] if beta else None,
        "fits": [info for _, info in members],
        "git_revision": revision(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "split_sha256": {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in zip(("train", "validation", "test"), (args.train, args.validation, args.test))
        },
    }
    output = Path(args.output)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temporary:
        path = Path(temporary.name)
        try:
            np.savez(temporary, metadata=json.dumps(metadata, sort_keys=True), weights=weights)
            temporary.flush()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)
    return metadata, prediction


def ablate(args):
    if args.likelihood == "auto":
        raise ValueError("Choose a fixed likelihood for paired ablations")
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    test_rows = read_rows(args.test)
    y, n = counts(test_rows)
    # Connected components keep related test events and experiments together.
    parents = {}

    def root(key):
        while key in parents:
            key = parents[key]
        return key

    for row in test_rows:
        entry = root(("entry", row["entry_id"]))
        if row["experiment_id"] is not None:
            experiment = root(("experiment", row["experiment_id"]))
            if entry != experiment:
                parents[experiment] = entry
        if args.holdout in {"company", "market", "concept"}:
            field = HOLDOUTS[args.holdout]
            group = root((field, row[field]))
            if group != entry:
                parents[group] = entry
    clusters = {}
    for index, row in enumerate(test_rows):
        clusters.setdefault(root(("entry", row["entry_id"])), []).append(index)
    indices = list(clusters.values())
    exposures = np.array([n[idx].sum() for idx in indices])
    sampled = None
    if len(indices) >= 2 and args.holdout != "time":
        sampled = np.random.default_rng(0).integers(0, len(indices), (2000, len(indices)))
    report = []
    previous = None
    levels = ["consumer", "company", "market", "relation", "strategy", "interactions"]
    for index, level in enumerate(levels):
        config = argparse.Namespace(**vars(args))
        config.blocks = min(index + 1, 5)
        config.plain = level != "interactions"
        config.output = directory / f"{level}.npz"
        metadata, r = train(config)
        r = np.clip(r, 1e-6, 1 - 1e-6)
        losses = np.column_stack((
            -(y * np.log(r) + (n - y) * np.log1p(-r)),
            y * (1 - r) ** 2 + (n - y) * r ** 2,
        ))
        by_cluster = np.array([losses[idx].sum(axis=0) for idx in indices])
        delta = {}
        if previous is not None:
            change = by_cluster - previous
            point = change.sum(axis=0) / exposures.sum()
            if sampled is not None:
                draws = change[sampled].sum(axis=1) / exposures[sampled].sum(axis=1)[:, None]
                interval = np.quantile(draws, [0.05, 0.95], axis=0).T.tolist()
            else:
                interval = [None, None]
            for j, metric in enumerate(("log_loss", "brier")):
                bounds = interval[j]
                delta[metric] = {
                    "point": point[j], "bootstrap_90": bounds,
                    "result": "not_decidable" if bounds is None else (
                        "improvement" if bounds[1] < 0 else "degradation" if bounds[0] > 0
                        else "change_not_distinguished_from_noise"
                    ),
                }
        report.append({"level": level, "metrics": metadata["test_metrics"], "delta": delta})
        previous = by_cluster
    return {"holdout": args.holdout, "bootstrap_clusters": len(indices), "levels": report}


def score_matrix(net, weights, x):
    return np.asarray([probabilities(net.forward(theta, x)[0]) for theta in weights])


def predict(args):
    rows = read_rows(args.rows)
    with np.load(args.model, allow_pickle=False) as artifact:
        metadata = json.loads(artifact["metadata"].item())
        weights = artifact["weights"]
    if metadata["format"] != 1:
        raise ValueError("Unsupported model format")
    x, _, diagnostics = transform(rows, metadata["encoder"], metadata["groups"])
    net = Network(metadata["input_dim"], metadata["pairs"], beta=metadata["beta"])
    predictions = score_matrix(net, weights, x)
    results, options = [], {}
    for index, (row, point, diagnostic) in enumerate(zip(rows, predictions.mean(axis=0), diagnostics)):
        scenario = row.get("scenario", {})
        context = {key: row[key] for key in ("entry_id", "company_id", "market_id", "concept_id", "segment_id", "launch_date")}
        context["attribution_window_days"] = metadata["attribution_window_days"]
        results.append({
            "r_point": point, "r_interval": None, "interval_kind": "none",
            "coverage_status": "not_evaluated", "scenario_flags": scenario,
            "entry_context": context, "diagnostics": diagnostic,
        })
        if args.compare:
            option = row["option"]
            share = row["segment_share"]
            if not np.isfinite(share) or not 0 <= share <= 1:
                raise ValueError("segment_share must be in [0, 1]")
            members = options.setdefault(option, {})
            if row["segment_id"] in members:
                raise ValueError("Comparison requires one row per option and segment")
            members[row["segment_id"]] = (share, predictions[:, index])
    paired = None
    if args.compare:
        if set(options) != {"A", "B"}:
            raise ValueError("Comparison requires options A and B")
        totals = {}
        for name, segments in options.items():
            if not np.isclose(sum(share for share, _ in segments.values()), 1):
                raise ValueError("Segment shares must sum to one per option")
            totals[name] = sum(share * rates for share, rates in segments.values())
        paired = {
            "r_a": totals["A"].mean(), "r_b": totals["B"].mean(),
            "tau_point": (totals["A"] - totals["B"]).mean(),
            "tau_interval": None, "interval_kind": "none",
            "coverage_status": "not_evaluated",
        }
    return {"status": "challenger", "estimand": "per_exposure_purchase_probability",
            "interpretation": "conditional_prediction", "rows": results, "paired_tau": paired}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "ablate"):
        fit = commands.add_parser(command)
        for name in ("train", "validation", "test", "output"):
            fit.add_argument(f"--{name}", required=True)
        fit.add_argument("--holdout", choices=HOLDOUTS, default="entry")
        fit.add_argument("--likelihood", choices=("auto", "binomial", "beta"),
                         default="auto" if command == "train" else "binomial")
        fit.add_argument("--steps", type=int, default=200)
        fit.add_argument("--seeds", type=int, default=5)
        if command == "train":
            fit.add_argument("--blocks", type=int, choices=range(1, 6), default=5)
            fit.add_argument("--plain", action="store_true")
    score = commands.add_parser("predict")
    score.add_argument("--model", required=True)
    score.add_argument("--rows", required=True)
    score.add_argument("--compare", action="store_true")
    demo = commands.add_parser("demo")
    demo.add_argument("directory")
    args = parser.parse_args(argv)
    try:
        if args.command in {"train", "ablate"}:
            if args.steps < 1 or args.seeds < 1:
                raise ValueError("--steps and --seeds must be positive")
            result = train(args)[0] if args.command == "train" else ablate(args)
        elif args.command == "predict":
            result = predict(args)
        else:
            from .demo import generate
            result = generate(Path(args.directory))
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(cli())
