# Proxy event list: market-entry and big-ad events with public lift figures

**Status: PROXY, NOT FOR MODEL SELECTION.** Outcomes are app-download or rank changes, not purchases within 14 days per delivered exposure. Use only to sanity-check whether a pipeline ranks events sensibly. Real selection still needs the data in `minimum-data-request.md`.

Updated 2026-11-17 (v2). Machine-readable copy with launch-time notes: `proxy-event-list.csv`.

- **Check = Read**: I opened the source page and took the numbers from it. **Snippet**: numbers come from search summaries only (several outlets agree).
- 33 events, 4 labeled miss or flat, 31 read from source. Misses are still too few (12%): the list is hit-heavy because brands and analysts publish wins.

## Caveats that apply to every row
- Baselines differ (prior day, prior week, 30 days before, month over month, vs a mid-January week). Compare only within one baseline type.
- Sensor Tower, Apptopia and Appfigures figures are third-party estimates, mostly percentages with no absolute counts.
- Rows are events (brand x market x date), not the spec's concept x segment x channel x window unit.
- Post-event spend is NOT a launch-time input (for example Pluto TV's +363% post-game spend). Only facts dated before the event may feed a model.
- Weak baselines inflate lifts. Crypto exchanges' downloads fell in the week before the 2022 game, so the prior-week lifts are overstated. Claude's downloads were already rising from a teaser before the 2026 game (about 62K/day to about 116K/day).
- Robinhood 2021 is confounded by GameStop news.

## Events
| # | Brand | Category | Event | Window | Mkt | Outcome | Value | Baseline | Label | Source | Check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Coinbase | crypto exchange | super_bowl_ad | 2022-02-13 | US | installs | +309% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 2 | eToro | crypto/trading | super_bowl_ad | 2022-02-13 | US | installs | +132% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 3 | FTX | crypto exchange | super_bowl_ad | 2022-02-13 | US | installs | +130% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 4 | DraftKings Sportsbook | sports betting | super_bowl_ad | 2022-02-13 | US | installs | +197% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 5 | Caesars Sportsbook | sports betting | super_bowl_ad | 2022-02-13 | US | installs | +147% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 6 | Vroom | used cars | super_bowl_ad | 2022-02 | US | installs | +111% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 7 | Greenlight | fintech | super_bowl_ad | 2022-02 | US | installs | +89% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 8 | Carvana | used cars | super_bowl_ad | 2022-02 | US | installs | +53% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 9 | AMC+ | streaming | super_bowl_ad | 2022-02 | US | installs | +38% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 10 | Oculus (Meta) | VR hardware | super_bowl_ad | 2022-02 | US | installs | +25% | prior_week | hit | [Sensor Tower via TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) | Read |
| 11 | Crypto.com | crypto exchange | super_bowl_ad | 2022-02-13 | US | downloads | no figure found | n/a | unknown | [Bloomberg via PYMNTS](https://www.pymnts.com/?p=1244177) | Read |
| 12 | Temu | shopping marketplace | market_entry_ad_push | 2022-10 | US | downloads | +194% | month_over_month | hit | [Sensor Tower blog (Temu US kickoff)](https://sensortower.com/blog/temus-us-kickoff-strong-remains-top-ranked-app) | Read |
| 13 | Temu | shopping marketplace | market_entry_ad_push | 2022-11 | US | downloads | +316% | month_over_month | hit | [Sensor Tower blog (Temu US kickoff)](https://sensortower.com/blog/temus-us-kickoff-strong-remains-top-ranked-app) | Read |
| 14 | Temu | shopping marketplace | super_bowl_ad | 2023-02-12 | US | downloads (DAU +13%) | +47% (memo says +53%) | prior_day | hit | [Sensor Tower blog (Temu US kickoff)](https://sensortower.com/blog/temus-us-kickoff-strong-remains-top-ranked-app) | Read |
| 15 | Temu | shopping marketplace | super_bowl_ad | 2024-02-11 | US | downloads | +34% (and -13% vs 2023 game) | prior_day | hit | [Apptopia via NBC News](https://www.nbcnews.com/tech/tech-news/temu-copilot-app-download-super-bowl-commercial-ad-rcna138471) | Read |
| 16 | Microsoft Copilot | AI assistant | super_bowl_ad | 2024-02-11 | US | App Store rank | No. 2 on Monday (no % given) | rank | hit | [Apptopia via NBC News](https://www.nbcnews.com/tech/tech-news/temu-copilot-app-download-super-bowl-commercial-ad-rcna138471) | Read |
| 17 | Pluto TV | streaming | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads | -5% | 30_days_before | miss | [Sensor Tower blog (Super Bowl LVIII)](https://sensortower.com/blog/super-bowl-lviii-ads-yielded-mixed-mobile-app-results-for-new-advertisers) | Read |
| 18 | Snapchat | social | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads | -6% | 30_days_before | miss | [Sensor Tower blog (Super Bowl LVIII)](https://sensortower.com/blog/super-bowl-lviii-ads-yielded-mixed-mobile-app-results-for-new-advertisers) | Read |
| 19 | Etsy | shopping marketplace | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads | -1% | 30_days_before | miss | [Sensor Tower blog (Super Bowl LVIII)](https://sensortower.com/blog/super-bowl-lviii-ads-yielded-mixed-mobile-app-results-for-new-advertisers) | Read |
| 20 | Opendoor | real estate | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads | relatively flat (no figure) | 30_days_before | flat | [Sensor Tower blog (puttin-on-the-ritz)](https://sensortower.com/blog/puttin-on-the-ritz) | Read |
| 21 | Popeyes | restaurant | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads (DAU +2%) | +14% | 30_days_before | hit | [Sensor Tower blog (puttin-on-the-ritz)](https://sensortower.com/blog/puttin-on-the-ritz) | Read |
| 22 | Homes.com | real estate | super_bowl_ad | 2024-02-12 to 03-12 | US | downloads (DAU +73%) | +94% | 30_days_before | hit | [Sensor Tower blog (puttin-on-the-ritz)](https://sensortower.com/blog/puttin-on-the-ritz) | Read |
| 23 | McDonald's | restaurant app | celebrity_meal_campaign | 2020-09-04 to 10-08 | US | installs (DAU +17%) | +11% first 7 days | prior_week | hit | [Sensor Tower blog (McDonald's celebrity meals)](https://sensortower.com/blog/mcdonalds-celebrity-meals-app-growth) | Read |
| 24 | McDonald's | restaurant app | celebrity_meal_campaign | 2020-10-05 to 11-01 | US | daily installs | about 46,000/day | absolute | hit | [Sensor Tower blog (McDonald's celebrity meals)](https://sensortower.com/blog/mcdonalds-celebrity-meals-app-growth) | Read |
| 25 | McDonald's | restaurant app | celebrity_meal_campaign | 2021-05-26 to 06-20 | US | installs (DAU +12%) | +23% first week | prior_week | hit | [Sensor Tower blog (McDonald's celebrity meals)](https://sensortower.com/blog/mcdonalds-celebrity-meals-app-growth) | Read |
| 26 | Temu | shopping marketplace | ad_push_new_market | 2025-04 | UK | downloads (DAU +10%) | more than doubled | month_over_month | hit | [Sensor Tower via Mexico Business News (also Reuters-based outlets)](https://mexicobusiness.news/ecommerce/news/shein-temu-shift-ad-budgets-europe-cut-spending-us) | Snippet (several outlets agree) |
| 27 | Shein | fashion marketplace | ad_push_new_market | 2025-04 | UK | downloads (DAU +5%) | +25% | month_over_month | hit | [Sensor Tower via Mexico Business News (also Reuters-based outlets)](https://mexicobusiness.news/ecommerce/news/shein-temu-shift-ad-budgets-europe-cut-spending-us) | Snippet (several outlets agree) |
| 28 | Meta Muse | AI app | ad_burst | 2026-09-16 | US | downloads | +73% | prior_day | hit | [Sensor Tower via 9to5Mac](https://9to5mac.com/2026/09/30/report-metas-muse-crosses-5-million-downloads-amid-massive-advertising-push/) | Read |
| 29 | Claude | AI assistant | super_bowl_ad | 2026-02-08 | world (US rank) | downloads | +211% (Feb 8-14 vs Jan 12-18) | vs_mid_jan_week | hit | [Appfigures](https://appfigures.com/resources/insights/claude-super-bowl-mobile-growth) | Read |
| 30 | Vroom | used cars | super_bowl_ad | 2021-02-07 | US | first-time installs | +119% | prior_day | hit | [Sensor Tower via Marketing Dive](https://www.marketingdive.com/news/how-some-super-bowl-lv-advertisers-scored-on-mobile/594800/) | Read |
| 31 | Robinhood | trading app | super_bowl_ad | 2021-02-07 | US | installs | +113% | prior_day (assumed) | hit | [Sensor Tower via Marketing Dive](https://www.marketingdive.com/news/how-some-super-bowl-lv-advertisers-scored-on-mobile/594800/) | Read |
| 32 | DraftKings | sports betting | super_bowl_ad | 2023-02 | US | new installs | +283% | prior_week | hit | [Sensor Tower Monday Mobile Memo 2023-02-21](https://sensortower.com/blog/monday-mobile-memo-2023-02-21) | Read |
| 33 | FanDuel | sports betting | super_bowl_ad | 2023-02 | US | new installs | +176% | prior_week | hit | [Sensor Tower Monday Mobile Memo 2023-02-21](https://sensortower.com/blog/monday-mobile-memo-2023-02-21) | Read |

## Launch-time inputs: what we actually have
- **Available now:** brand, category, event type, date, market. Spend and celebrity for the three McDonald's campaigns. Ad-impression share for Meta Muse (up to 50% of Meta's own daily ad impressions, 9/14-9/27). The message of Claude's ad, per Appfigures' summary.
- **Missing for nearly every event:** the creative itself (video, script, length, call to action), pre-event spend, and audience or channel split. These must come from material dated before each event, such as the ad video and press releases. Not collected yet.

## Searched and not found
- Luckin Coffee, Pop Mart, TikTok Shop US entry: no usable download figures.
- Temu / Shein Europe and Japan first-month figures; Brazil downloads (only ad spend found).
- Super Bowl LIX (2025) brand lifts: Sensor Tower's report is gated.
- Crypto.com 2022 and Adweek's one-month figures: no numbers (paywall).
- Super Bowl 2021 other brands (Mercari, Fiverr, Reddit, DoorDash): no download figures.

## Next steps
1. Add launch-time creative inputs for the 33 events from pre-event material only.
2. Add 15-25 more events, prioritizing misses, and drop or flag Snippet rows.
3. Pick one comparable outcome (for example 7-day installs vs prior 28-day average) and keep only events where it can be computed.
