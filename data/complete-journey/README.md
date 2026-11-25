# Complete Journey training data

This derived training CSV contains 7,208 anonymized household–campaign records across 30 retail campaigns. It was constructed from the original two-year dunnhumby Complete Journey tables. [Publisher](https://www.dunnhumby.com/source-files/) · [Source archive](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey)

The binary target, `bought_campaign_catalog_product_14d`, records whether a household purchased at least one eligible catalog product within 14 days of the campaign start. The `offer_mapping` column distinguishes confirmed full bundles from possible coupon pools. Historical price references use pre-campaign transactions.

The `split` column is a household-level assignment. For campaign-level evaluation, use campaign IDs to construct disjoint campaign splits and exclude IDs, split metadata, and the target from model inputs.
