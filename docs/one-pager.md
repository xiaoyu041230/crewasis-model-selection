# Launch-time purchase-rate models: status one-pager (2026-11-18)

**Bottom line:** the evaluation pipeline is built and tested, but no model has been compared on real purchase data, and neither public proxy (event lifts, video likes) can name a winner. On 20,000 real videos, text models only tie a platform-and-channel baseline. Real labeled rows are the blocker.

## 1. The models
Four candidates from the six provided papers, plus three reference baselines. Every row is concept x company x market x segment x arm x channel x window; the target is purchase rate r = y/n (14-day purchases over delivered exposures), using launch-time inputs only.

| | Model | Idea | Status |
|---|---|---|---|
| A | Text regression | Fine-tuned LLM predicts logit(r) from the ad text | **Stand-in only:** ridge regression on text. The LoRA LLM is not built. |
| B | Similar-case retrieval | Find similar past creatives, feed their outcomes to a boosted model | **Stand-in only:** text embeddings and scikit-learn boosting (no image encoder, no CatBoost). |
| C | Respondent-imitating LLM | LLM answers as survey respondents, reads P(buy) | Pipeline written, **never run** (no LLM access, no fine-tuning). |
| D | Persona LLM + calibration | LLM answers as a consumer-group persona, then calibrated | Pipeline written, **never run**. |
| R0-R2 | Baselines | Historical mean; logit on structured fields; embeddings, PCA, logit | Built and run. |

## 2. Metrics
- **For real data (built, not yet run on real data):** log loss, Brier (with its model-independent part shown separately), calibration error (ECE), mean absolute error in percentage points, and pairwise ranking accuracy inside one entry/segment/channel/window. All exposure-weighted, same weights and same calibration step for every model, reported before and after calibration.
- **For the proxy screen:** log loss (primary), Brier, AUC, and rank correlation with reported lift, each with a 95% interval from a cluster bootstrap. Splits are rolling by year (train on the past only). Rules were fixed in `docs/proxy-protocol.md` before the run.

## 3. Data
- **Real labels (exposures and purchases): none.** The provided CSV has only public views, likes and comments, which are post-launch outcomes and cannot be inputs. The minimum request for a partner is in `docs/minimum-data-request.md`.
- **Proxy data:** 86 public events (Super Bowl ads, market entries, product launches, holiday campaigns) with reported changes in app downloads or rank, from Sensor Tower, Appfigures, Apptopia, TechCrunch, NBC, CNBC and similar. 46 meet the protocol (comparable baseline, downloads or rank, source opened).
- **Views proxy:** the provided CSV, 177k videos; 20,000 sampled. Real counts and text, but likes, not purchases.
- **Synthetic data:** used only to test that the code runs. It says nothing about real performance.

## 4. Result (proxy screen)
Hit = reported change of +10% or more. 46 eligible events: 37 hits, 9 non-hits; 5 non-hits land in scored test years.

| Model | Log loss (95% interval) | AUC |
|---|---|---|
| R0 historical mean | 0.517 (0.20-0.76) | 0.51 |
| R1 structured logit | 0.561 (0.12-0.76) | 0.64 |
| R2 embedding-PCA-logit | 0.572 (0.22-0.72) | 0.66 |
| A text regression (stand-in) | **0.498** (0.37-0.59) | 0.61 |
| B retrieval + boosting (stand-in) | 0.524 (0.36-0.70) | 0.71 |

**Verdict: inconclusive, no winner.** The protocol needs 20 scored non-hits and has 5. A is nominally lowest, but its gap to every other model, including the plain mean, is inside the noise. C and D were not run.

## 4b. Result (views proxy: 20,000 real videos, n = views, y = likes)
Source: the provided CSV (177k videos with views, likes, caption), 20,000 sampled. Split by channel, 5 folds, same weights for every model. Real counts and real text, but the outcome is like rate, not purchases.

| Model | Log loss (95% interval) | Paired difference vs R1 |
|---|---|---|
| R0 historical mean | 0.1452 (0.133-0.158) | worse, interval excludes 0 |
| R1 platform + channel only | **0.1381** (0.127-0.151) | reference |
| R2 text embedding | 0.1404 (0.129-0.153) | worse |
| A text regression, calibrated | 0.1384 (0.127-0.151) | tie (-0.0010 to +0.0017) |
| B retrieval + boosting, calibrated | 0.1379 (0.127-0.150) | tie (-0.0016 to +0.0010) |

Without calibration A (0.1439) and B (0.1417) are worse than R1. **Reading: text adds nothing detectable over platform and channel.** Only 134 comparable pairs, too few for ranking claims. Views are not delivered exposures and most videos are not ads. C and D not run.

## 5. How to interpret
- **Do say:** the pipeline works and is leak-checked; on public proxy data the stand-ins for A and B did not clearly beat simple baselines, and they cannot be told apart.
- **Do not say:** that any model is best or that these results predict purchases. The proxy outcome is app downloads or rank, not purchases per exposure.
- **Weak spots:** only 5 scored non-hits; some events are broadcaster demand or launch fade, not ad effect; baselines differ across sources; third-party estimates are unaudited; A and B are simplified versions of the papers' methods.
- **Next step:** obtain labeled rows (exposures, purchases, arm, segment, channel, window, creative) from a seller or partner, then run the same pipeline, including C and D with a real LLM.
