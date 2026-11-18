# Proxy screening protocol (fixed before the expanded run)

Written 2026-11-18, before any result on the expanded event list exists. Changing a rule after seeing results voids the screening; if a rule must change, record the change and the reason here and rerun everything.

**What this can and cannot do.** It screens candidates on a proxy outcome (did downloads or rank rise after a launch-time ad event). It can shortlist. It cannot crown a final winner: the outcome is not purchases per delivered exposure, and A and C are trained here on a coarse hit/miss label rather than real rates.

## 1. Data
- Primary analysis uses rows with `check = Read` and a reported change on a comparable baseline (prior day, prior week, 30 days before, month over month). Rows with `Snippet`, rank-only or `unknown` outcomes are excluded from the primary run and used only in a sensitivity run.
- **Hit** = reported change of +10% or more. **Non-hit** = anything below +10% (down, flat, or a small rise). The threshold is fixed now and is not tuned.
- Inputs are launch-time only: brand, category, event type, market, year, and creative or pre-event facts stated by a source dated before the event. Post-event spend, ranks and lifts are never inputs.
- Duplicate events (same brand, same game or launch, same market) are merged into one row.

### Clarifications made on 2026-11-18 after the data was merged but before any model was run on it
- **Metric type:** a row is eligible only if its outcome metric is downloads, installs or rank-based, because the target is "did downloads or rank rise". Rows about DAU, revenue, web traffic, ad spend or concurrent players are excluded.
- **Baseline normalisation:** a baseline is comparable only if its type is exactly prior_day, prior_week, 30_days_before or month_over_month. "Other" baselines (peer apps, absolute counts, year over year, average of several weeks, ranks) are not comparable and are excluded.
- **Lift parsing:** the first signed percentage in the outcome value is the lift (for example "+311%", "-42%", "(-66%)"). Rows without one are excluded.
- **Bootstrap unit:** rows from the same event are correlated, so resampling is by cluster = launch year-month x event type, not by single row. Intervals are still optimistic because events within a year also share conditions.
- **Calibration:** not applied in this run (too few rows to fit it on a held-out share); all models are scored raw.
- **Launch decay is kept** as non-hit rows (Clubhouse, BeReal, Sora). It measures post-launch fade, not an ad lift; the report must say so.

## 2. Models
R0 historical mean, R1 structured logit, R2 embedding-PCA-logit, A (text-regression stand-in), B (retrieval + boosting stand-in). Defaults in code are used as they are, one configuration each, no tuning on test years. C and D are excluded unless run on a real LLM under the same rules.

## 3. Split
Rolling origin by calendar year: train on all earlier years, test on the next year. A test year is scored only if its training set has at least 10 rows and at least 3 non-hits. Leave-one-event-out is reported as a secondary view and labeled optimistic (same-game events stay in training).

## 4. Metrics
- Primary: pooled log loss over all scored test rows (equal weight per event).
- Secondary: Brier, AUC (hit vs non-hit), and Spearman between predicted hit probability and reported lift inside one baseline type (only for groups of at least 8 events).
- Every number gets a 95% interval from a paired bootstrap over events (2,000 resamples).

## 5. Winner rule
- A model is the **proxy winner** only if its pooled log loss is lower than R0's and lower than every other model's, and the paired 95% interval of the difference against each of them excludes zero.
- Otherwise the result is **no winner**. The shortlist is every model whose interval against the best model includes zero, plus the best model. Baselines beat by no candidate are reported as such.
- If fewer than 3 test years are scored, or fewer than 20 non-hits are scored in total, the result is reported as **inconclusive** regardless of the numbers.

## 6. Reporting
State the number of events, hits, non-hits, scored years, the shortlist, and every deviation from this protocol. Label the report "proxy screen, not model selection".
