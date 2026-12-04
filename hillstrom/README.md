# Hillstrom e-mail campaign: purchase prediction

Everything for the Hillstrom dataset lives in this folder.

## Data
The MineThatData E-Mail Analytics Challenge (Kevin Hillstrom, 2008).
64,000 existing customers were randomly sent a men's e-mail, a women's e-mail, or no e-mail.
The target `conversion` is 1 if the customer bought within 14 days, otherwise 0 (578 buyers, 0.9 percent).
Source: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv

The raw file is included as `data/hillstrom.csv` so the notebooks run without a download.
If it is missing, each notebook downloads it from the source.

The author did not state a license, so the file is included for reproducibility only.
Commercial use and wider redistribution are not cleared.
Use this folder for method and pipeline validation, not for a production model, until the author permits commercial use.

## Notebooks
Run them from this folder so the relative `data/` path resolves.

| Notebook | What it does |
|---|---|
| `hillstrom_purchase_model.ipynb` | Baseline, logistic regression and gradient boosting, calibration, the Yes or No decision, the causal e-mail effect, and uplift targeting. |
| `hillstrom_model_comparison.ipynb` | Seven models side by side (baseline, linear regression, logistic regression, Naive Bayes, decision tree, random forest, gradient boosting). |

## Run
```
cd hillstrom
pip install -r requirements.txt
jupyter lab
```

## Inputs and leakage
Inputs: `recency`, `history`, `history_segment`, `mens`, `womens`, `newbie`, `zip_code`, `channel`, and `segment` (the randomized e-mail arm).
`visit` and `spend` happen after the e-mail and are never used as inputs.
