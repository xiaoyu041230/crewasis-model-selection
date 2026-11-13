# Minimum data request (English)

One table. Each row is one record: concept × company × market × segment × arm × channel × window.

| Field | Notes |
|---|---|
| exposure count (`n_exposures`) | exposures delivered, not video views |
| purchases (`n_conversions`) | purchases attributed within 14 days of exposure |
| creative ID | links to the video or copy, as fixed before launch |
| company, market | who sold where |
| launch date, window start/end | for train/calibration/test splits |
| entry ID | one launch = one ID; all its rows stay in the same split |
| audience segment | optional at first; add later if hard to get |

Plus the creative files (video/image, copy, hashtags) known before launch.
Pre-launch context (price, competitor price median, category, local awareness or a labeled search-index proxy) is helpful.

Quality checks: exposure and purchase logs join on the same key and segment definition; window complete (window end + 14 days passed); purchases <= exposures; returns/cancellations rule stated.

Rough size (estimate, not validated): a few dozen launches, a few concepts each, tens of thousands of exposures per concept.
Not valid as labels: public view counts, page "sold" numbers, simulated data.
