# Proxy event list: market-entry and big-ad events with public lift figures

**Status: PROXY, NOT FOR MODEL SELECTION.** Outcomes are app-download or rank changes, not purchases within 14 days per delivered exposure. Use only to sanity-check whether a pipeline ranks events sensibly. Real selection still needs the data in `minimum-data-request.md`.

Built 2026-11-17 from public web pages. "Read" = I opened the page and took numbers from it. "Snippet" = numbers come only from a search-result summary; open the source before relying on them.

## Caveats that apply to every row
- Different sources use different baselines (day over day, prior week, 30 days before vs after, month over month). Do not compare values across baseline types.
- Sensor Tower and Apptopia estimates are third-party and unaudited. Absolute counts are not published for most rows.
- Ad spend and creative details (launch-time inputs) are mostly NOT in these sources yet. They must be added from launch-time material only.
- Includes misses (negative values) on purpose, so a model can be tested on telling hits from misses.
- Rows are events (brand x market x date), not the spec's concept x segment x channel x window unit.

## Events

| # | Brand | Event | Date / window | Market | Outcome (as reported) | Baseline | Source | Check |
|---|---|---|---|---|---|---|---|---|
| 1 | Coinbase | Super Bowl ad | 2022-02-13 | US | installs +309% | prior week | [TechCrunch](https://techcrunch.com/2022/02/17/super-bowl-ads-boosted-crypto-app-downloads-by-279-led-by-coinbase/amp) (Sensor Tower) | Read |
| 2 | eToro | Super Bowl ad | 2022-02-13 | US | installs +132% | prior week | same | Read |
| 3 | FTX | Super Bowl ad | 2022-02-13 | US | installs +130% | prior week | same | Read |
| 4 | DraftKings Sportsbook | Super Bowl ad | 2022-02-13 | US | installs +197% | prior week | same | Read |
| 5 | Caesars Sportsbook | Super Bowl ad | 2022-02-13 | US | installs +147% | prior week | same | Read |
| 6 | Vroom | Super Bowl ad | 2022-02 | US | installs +111% | prior week | same | Read (date not stated) |
| 7 | Greenlight | Super Bowl ad | 2022-02 | US | installs +89% | prior week | same | Read (date not stated) |
| 8 | Carvana | Super Bowl ad | 2022-02 | US | installs +53% | prior week | same | Read (date not stated) |
| 9 | AMC+ | Super Bowl ad | 2022-02 | US | installs +38% | prior week | same | Read (date not stated) |
| 10 | Oculus (Meta) | Super Bowl ad | 2022-02 | US | installs +25% | prior week | same | Read (date not stated) |
| 11 | Crypto.com | Super Bowl ad | 2022-02-13 | US | downloads dipped slightly (no number found) | n/a | [Adweek](https://www.adweek.com/commerce/the-crypto-bowl-did-the-big-game-give-crypto-exchanges-a-boost-1-month-out/) | Snippet; miss, needs number |
| 12 | Temu | US entry, heavy social ads | 2022-10 | US | downloads +194% | month over month | [Sensor Tower](https://sensortower.com/blog/temus-us-kickoff-strong-remains-top-ranked-app) | Read |
| 13 | Temu | US entry, heavy social ads | 2022-11 | US | downloads +316% | month over month | same | Read |
| 14 | Temu | Super Bowl ad | 2023-02-12 | US | downloads +47% (another Sensor Tower memo says +53%); DAU +13% | prior day | same, plus [memo](https://sensortower.com/blog/monday-mobile-memo-2023-02-21) | Read (first); memo snippet |
| 15 | Temu | Super Bowl ad | 2024-02-11 | US | downloads +34% | prior day | [NBC News](https://www.nbcnews.com/tech/tech-news/temu-copilot-app-download-super-bowl-commercial-ad-rcna138471) (Apptopia) | Snippet |
| 16 | Pluto TV | Super Bowl ad | 2024-02-12 to 03-12 | US | downloads -5% | 30 days before game | [Sensor Tower](https://sensortower.com/blog/super-bowl-lviii-ads-yielded-mixed-mobile-app-results-for-new-advertisers) | Read; miss |
| 17 | Snapchat | Super Bowl ad | same | US | downloads -6% | same | same | Read; miss |
| 18 | Etsy | Super Bowl ad | same | US | downloads -1% | same | same | Read; miss |
| 19 | Popeyes | Super Bowl ad | same | US | downloads +14% | same | same | Read |
| 20 | Homes.com | Super Bowl ad | same | US | downloads +94% | same | same | Read |
| 21 | McDonald's | Travis Scott Meal | 2020-09-04 to 10-08 | US | installs +11%, DAU +17% (first 7 days); spend >$6.8M | prior week | [Sensor Tower](https://sensortower.com/blog/mcdonalds-celebrity-meals-app-growth) | Read |
| 22 | McDonald's | J Balvin Meal | 2020-10-05 to 11-01 | US | about 46,000 daily installs; spend >$9M | none (absolute) | same | Read |
| 23 | McDonald's | BTS Meal | 2021-05-26 to 06-20 | US | installs +23% (first week); spend >$10M | prior week | same | Read |
| 24 | Temu | Ad push into UK | 2025-04 | UK | downloads more than doubled | month over month | [Mexico Business News](https://mexicobusiness.news/ecommerce/news/shein-temu-shift-ad-budgets-europe-cut-spending-us) (Sensor Tower) | Snippet |
| 25 | Shein | Ad push into UK | 2025-04 | UK | downloads +25% | month over month | same | Snippet |
| 26 | Meta Muse | Ad ramp-up | 2026-09-16 | US | downloads +73% | prior day | [9to5Mac](https://9to5mac.com/2026/09/30/report-metas-muse-crosses-5-million-downloads-amid-massive-advertising-push/) | Snippet |
| 27 | Claude | Super Bowl ad | 2026-02-13 | US | App Store rank 41 to 7 | rank before | [NewsBytes](https://www.newsbytesapp.com/news/science/claude-climbs-app-store-charts-after-super-bowl-ad-campaign/tldr) | Snippet; secondary source |

## Searched and not found
- Luckin Coffee US entry, Pop Mart US entry, TikTok Shop US launch: no usable download figures.
- Temu / Shein Europe and Japan first-month figures.
- Super Bowl LIX (2025) brand-level lift: Sensor Tower's report is gated.
- Per-brand figures for Crypto.com 2022 and the 2023 advertisers other than Temu.

## Next steps to make this usable
1. Open the "Snippet" sources and confirm numbers before use.
2. Add launch-time inputs per event (creative, category, spend if public) using only material dated before the event.
3. Add 15-25 more events, aiming for as many misses as hits.
4. Decide a single comparable outcome (for example, 7-day installs vs prior 28-day average) and only use events where it can be computed.
