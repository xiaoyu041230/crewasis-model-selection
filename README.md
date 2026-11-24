# Crewasis entry response challenger

Train a small neural ensemble to estimate first-flight purchase probability per exposure. It combines fixed text vectors with consumer, company, market, company–market relation, and entry strategy features. The network learns selling-point × relation and price × purchasing-power interactions. It treats estimates as conditional predictions.

The default evaluator runs the neural challenger. The original candidates and flat CSV workflow remain available with `--legacy`. See the [original model-selection notes](docs/original-model-selection.md) for their design.

## Run the synthetic demo

Use Python 3.12 with the versions in [requirements.txt](requirements.txt).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m crewasis.run_eval --synthetic
work=$(mktemp -d)
python -m crewasis demo "$work"
python -m crewasis.run_eval --train "$work/train.jsonl" \
  --validation "$work/validation.jsonl" --test "$work/test.jsonl" \
  --output "$work/model.npz" --holdout entry --steps 25
python -m crewasis predict --model "$work/model.npz" \
  --rows "$work/options.jsonl" --compare
```

The demo vectors and labels are synthetic. The CLI prints JSON. The model checkpoint stores preprocessing, weights, dispersion if fitted, training diagnostics, split fingerprints, package versions, and the Git revision when available. Prediction validates the embedding contract against the checkpoint. Identical features yield identical point estimates under the same checkpoint and numerical runtime. Company, market, entry, and experiment IDs are excluded from the numerical features.

## Use measured data

Write one JSON object per line in the shape emitted by `demo`. Join source tables to each aggregate row before running the CLI.

| Inputs | Fields and handling |
| --- | --- |
| Identity | `entry_id`, `company_id`, `market_id`, `concept_id`, `segment_id`, `launch_date` |
| Text | `text_embedding` from a frozen model and `encoder_version` identifying its revision, pooling, and truncation. Use one stable encoder per checkpoint. Generate vectors outside the CLI. A zero vector flags missing text. |
| Consumer | `consumer.concept_attr` with three human-confirmed attributes, `need_profile` with two values, `price_sensitivity`, `segment_budget_index` |
| Company | `company.category`, `positioning_vector` with three values, `portfolio_breadth`, `origin`, `scale_proxy` |
| Market | `market.language`, `region`, `demand_index`, `competition_hhi`, `competitor_price_median`, `competitor_price_iqr`, `channel_mix`, `purchasing_power_index`, `ad_cost_index`, optional `as_of` |
| Relation | `relations` records keyed by company and market with optional `segment_id`. Each usable record has `as_of`, `measurement_date`, and `measurement_source`. Values include `local_awareness`, `local_trust`, `channel_coverage`, `tenure_months`, and `existing_customer_share`. The latest eligible segment record takes priority over the latest eligible market record. |
| Strategy | `strategy.launch_price`, `rel_price_own`, `localization_score`, `plan_channel_mix`, `plan_freq`, `plan_reach`. The model computes competitor-relative price from the local market median. Both channel vectors share the same three-channel ordering. |
| Labels | `experiment_id` (null for observational rows), `arm`, `channel`, `window_start`, `window_end`, `unit: "exposure"`, `window_complete: true`, `attribution_window_days`, `n_exposures`, `n_conversions`, and `randomization_valid: false` for a known broken experiment. |

Use ISO dates. Keep one attribution window per model and supply exposures and purchases from completed windows. Plan features should reflect the inputs available at launch. Missing and unseen feature values are flagged. `--compare` requires rows labeled `option: "A"` or `"B"` and one `segment_share` per segment. Shares must sum to one within each option. The CLI computes segment-weighted rates and the difference within each ensemble member before averaging. A `scenario` object can override relation inputs for sensitivity analysis and the supplied overrides are echoed in the prediction.

## Evaluate

Supply disjoint train, validation, and test files. Choose `--holdout concept|company|entry|market|time` for the claim under study. The CLI rejects shared entry and experiment IDs, shared holdout entities, and near-duplicate vectors with identical attributes across files. The time audit also requires outcome windows to precede the next split. For larger datasets the near-duplicate check should move to a blocked or indexed implementation.

The train report uses the original evaluator’s exposure-weighted log loss, Brier score, MAE in percentage points, and quantile ECE. It also reports fixed reliability bins. Run `python -m crewasis ablate --help` for a fixed-split comparison from consumer inputs through the interaction model. It reports paired cluster-bootstrap differences for log loss and Brier. The test split should be reserved for the final evaluation once feature and encoder choices are fixed.

## Prototype scope

The CPU implementation uses NumPy and SciPy L-BFGS with a weight penalty and validation checkpoint selection. The prototype uses two affine-free normalization layers and GELU. It derives the input width from the actual vocabularies and flags. The companion spec's AdamW/dropout grid, local transfer calibration, encoder selection, ranking and experiment-effect metrics, and conformal evaluation remain pending. The automatic likelihood rule is a Pearson residual screen using row count for normalization, with manual binomial and beta-binomial options. It is a heuristic because the penalized network's effective degrees of freedom are unknown.

Prediction returns point estimates and `interval_kind: "none"` with `coverage_status: "not_evaluated"`. Real campaigns and the referenced companion Tech Spec are needed for contract reconciliation and calibration. The challenger status makes no claim about accuracy, transfer, or deployment readiness.
