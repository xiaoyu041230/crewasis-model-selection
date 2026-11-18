# Proxy screen results, expanded list (2026-11-18)

**PROXY SCREEN, NOT MODEL SELECTION. Verdict under the pre-fixed protocol: INCONCLUSIVE. No winner can be named.**

Rules: `docs/proxy-protocol.md` (fixed before this run; clarifications logged there). Data: `docs/proxy-event-list.csv` (86 events, 46 eligible). Command: `PYTHONPATH=src python3 -m crewasis.proxy_eval docs/proxy-event-list.csv`.

Run: baselines R0-R2 and offline stand-ins for A (ridge on text) and B (retrieval + boosting). C and D were not run (no real LLM). All models scored raw, default settings, no tuning.

## Output
```
PROXY SCREEN. 86 events listed, 46 eligible under the protocol; 37 hits (lift >= +10%), 9 non-hits.
Not for model selection. C and D not run (no real LLM). Models A and B are offline stand-ins.

Eligibility by baseline: {'prior_week': 25, 'month_over_month': 9, 'prior_day': 7, '30_days_before': 5}
Always-predict-hit accuracy (all eligible): 0.804 

Rolling-origin years:
  test_year  test_rows  test_nonhits  train_rows  train_nonhits  scored
      2020          1             0           0              0   False
      2021          6             1           1              0   False
      2022         15             3           7              1   False
      2023          3             0          22              4    True
      2024         15             3          25              4    True
      2025          4             1          40              7    True
      2026          2             1          44              8    True 

Pooled test rows: 24, non-hits: 5, scored years: 4
    log_loss  ll_lo  ll_hi  brier    auc
R0     0.517  0.196  0.755  0.167  0.511
R1     0.561  0.115  0.763  0.146  0.637
R2     0.572  0.220  0.724  0.172  0.658
A      0.498  0.371  0.589  0.159  0.611
B      0.524  0.356  0.697  0.171  0.711 

Best by log loss: A. Paired difference (best minus other), 95% cluster-bootstrap interval:
  A - R0: -0.019  [-0.270, +0.223]
  A - R1: -0.063  [-0.237, +0.260]
  A - R2: -0.074  [-0.167, +0.152]
  A - B: -0.025  [-0.136, +0.031]

VERDICT: INCONCLUSIVE: 4 scored year(s) (need 3) and 5 scored non-hits (need 20). 

Spearman (predicted hit probability vs reported lift), groups with >= 8 rows:
   baseline model  n  spearman
prior_week    R0 11    -0.070
prior_week    R1 11     0.057
prior_week    R2 11    -0.175
prior_week     A 11    -0.055
prior_week     B 11     0.046
```

## How to read it
- **The protocol's own gate stops the claim.** It needs at least 20 scored non-hits; the scored years contain 5. So the verdict is inconclusive whatever the numbers say.
- **A has the lowest log loss, but its advantage is inside the noise.** Every paired interval against another model includes zero, and the baseline R0 (always the training hit rate) is within 0.02 of it.
- **AUCs of 0.5 to 0.7 rest on 5 non-hits.** One event changes them a lot.
- **Spearman is about zero for every model** in the only group large enough (prior-week, 11 events).
- **Only 46 of 86 events are eligible.** The rest were excluded mechanically: no comparable baseline (peer apps, absolute counts, year over year, ranks), a metric that is not downloads or rank, a Snippet source, or no parseable percentage.
- **Non-hits are partly launch fade** (Clubhouse, BeReal, Sora) and not ad lift. A model can score on them by learning "product launch means decline".
- **Clusters are correlated** (same game, same year); intervals are optimistic.

## What would change this
Fewer than 20 scored non-hits means more events where an ad did not lift downloads, on a comparable baseline, with pre-event creative information. Public sources rarely publish those. Real labeled rows (`docs/minimum-data-request.md`) are the way to a real comparison.
