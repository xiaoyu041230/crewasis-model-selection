# Proxy run results (2026-11-17)

**PROXY, NOT FOR MODEL SELECTION. Nothing here says which candidate is better.**

Command: `PYTHONPATH=src python3 -m crewasis.proxy_eval docs/proxy-event-list.csv`

What was run: baselines R0-R2 and the offline stand-ins for A (ridge on text) and B (retrieval + boosting). C and D were NOT run (no real LLM access; a mock would be meaningless).
How events became rows: n=1, y=1 for a hit, y=0 for a miss or flat; 1 row (Crypto.com, no figure) dropped. Features are launch-time only (category, event type, market, year, brand, creative note where one exists). The reported lift is never an input.

## Output
```
PROXY RUN: 32 events, 4 non-hits, 28 hits. Not for model selection.

Always-predict-hit accuracy: 0.875 

Forward-in-time availability of misses:
  test_year  test_rows  train_rows_before  train_misses_before  test_misses
      2020          2                  0                    0            0
      2021          3                  2                    0            0
      2022         12                  5                    0            0
      2023          3                 17                    0            0
      2024          8                 20                    0            4
      2025          2                 28                    4            0
      2026          2                 30                    4            0 

Leave-one-EVENT-out (optimistic: other events of the same game stay in training)
        log_loss  brier  auc_hit_vs_miss  rho_30_days_before  rho_prior_week  rho_prior_day
R0         0.413  0.117            0.000              -0.866             NaN            NaN
R1         0.386  0.112            0.357              -0.866          -0.570         -0.316
R2         0.321  0.100            0.821              -0.600          -0.099          1.000
A          0.454  0.138            0.839              -0.600          -0.108          1.000
B          0.495  0.157            0.562              -0.900          -0.464          0.800
R0+cal     0.377  0.109            0.000              -0.866             NaN            NaN
R1+cal     0.357  0.108            0.464              -0.894          -0.792         -0.316
R2+cal     0.314  0.107            0.884              -0.100          -0.086          1.000
A+cal      0.411  0.133            0.848              -0.600           0.011          1.000
B+cal      0.834  0.178            0.616              -0.300           0.244          0.800 

Leave-one-YEAR-out (uses future years: not deployable)
        log_loss  brier  auc_hit_vs_miss  rho_prior_week  rho_prior_day
R0         1.865  0.147            0.071          -0.180         -0.632
R1         1.858  0.148            0.071          -0.233         -0.800
R2         1.869  0.151            0.071          -0.022         -0.200
A          2.028  0.208            0.071          -0.095         -0.400
B          2.002  0.198            0.071          -0.428         -0.400
R0+cal     1.972  0.192            0.071          -0.180         -0.632
R1+cal     1.968  0.197            0.071          -0.233         -0.800
R2+cal     1.942  0.189            0.071           0.147         -0.200
A+cal      1.976  0.198            0.071          -0.153         -0.400
B+cal      2.007  0.204            0.071          -0.138         -0.400 

```

## How to read it
- **All 4 non-hits are Super Bowl 2024 events** (Pluto TV, Snapchat, Etsy, Opendoor). Holding out that year leaves no misses to learn from (see the forward table: no misses before 2025), so AUC there is about 0.07 for every model, which is just "nothing to learn".
- **Leave-one-event-out AUC (0.82-0.88 for R2 and A) is not evidence.** The other 2024 events stay in training and the year token identifies the game, so the model memorizes "2024 is the bad year". With only 4 misses, one event moves AUC a lot.
- **R0 AUC of 0.000 is an artifact** of leave-one-out averaging (holding out a miss raises the mean of the rest).
- **Spearman columns use 4-11 points** and mix events from one game; treat them as noise. They compare predicted hit probability with reported lift inside one baseline type.
- **Always predicting "hit" is right 87.5% of the time**, which beats the log loss of most models.
- **Forward-in-time evaluation is impossible for misses**: before 2025, no miss exists.
