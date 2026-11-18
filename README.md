# CREWASIS model selection: four candidates from research papers

Goal: choose among four prediction approaches on one shared task. At launch, predict the 14-day exposure-attributed purchase rate (0 to 1) per record.

## Status (2026-11-13)
- Design: done. See `docs/four-candidate-design.md`.
- Models run: none. All example numbers are illustrative.
- Blocker: no real labels (exposure count and 14-day attributed purchases). Public data cannot supply them.

## Candidates
| | Approach | Source paper |
|---|---|---|
| A | Fine-tuned LLM text regression | Generative Brand Choice |
| B | Similar-case retrieval + gradient boosting | Image-Based Similarity for Demand Forecasting |
| C | Fine-tuned GPT imitating respondents | Using LLMs for Market Research |
| D | LLM consumer-group persona + calibration | Twin-2K-500 |

Demand Estimation with Text and Image Data is not a candidate (needs competitor choice sets); only its embedding idea is kept as a baseline.

## Next
1. Get a small real batch from a customer/partner: `docs/minimum-data-request.md`.
2. Run label-matching checks, then see which holdout tests are possible.
3. Run the four candidates under identical splits and metrics.

## Not in this repo
Raw data, paper PDFs, the internal spec and the video list CSV (see `.gitignore`).

## Code (`src/crewasis/`)

Shared pipeline plus the four candidates and reference baselines. Python 3 with numpy, pandas, scikit-learn, scipy only.

```bash
python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m crewasis.run_eval --synthetic --mock-llm
PYTHONPATH=src python3 -m crewasis.run_eval --csv data/rows.csv   # real rows, schema in schema.py
```

| Piece | File | Status |
|---|---|---|
| Row schema, leakage check (`as_of <= launch_date`) | `schema.py` | built, tested |
| Metrics: log loss, Brier, ECE, MAE (pp), pairwise | `metrics.py` | built, tested |
| Splits: entry-grouped folds, label-lag time split | `splits.py` | built, tested |
| Shared calibration (Platt), reported before and after | `calibration.py` | built |
| Baselines R0 mean, R1 structured logit, R2 embedding-PCA-logit | `models.py` | built, run on synthetic data |
| A text regression on logit(r) | `candidates/a_text_regression.py` | **stand-in** (ridge on TF-IDF), not the LoRA LLM |
| B retrieval + boosting | `candidates/b_retrieval_gbm.py` | **stand-in** (text embeddings, sklearn boosting instead of CatBoost / image embeddings) |
| C respondent-imitating LLM | `candidates/c_respondent_llm.py` | pipeline written; fine-tuning not run, no real LLM call made |
| D persona LLM + calibration | `candidates/d_persona_llm.py` | pipeline written; no real LLM call made |
| LLM backends | `llm.py` | `MockLLM` tested; OpenAI / Anthropic backends written, never run |

**Not evidence yet.** All runs so far use synthetic data with a planted structure, and C/D use a mock LLM whose numbers are meaningless. No real model comparison has been made. Real selection still needs labeled rows (see `docs/minimum-data-request.md`). The 33-event proxy list has no n or y and is not loaded by this pipeline.
