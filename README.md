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
