# Synthetic Customs Document Dataset v1

100% synthetic dataset for TF-IDF + Logistic Regression. No real company or workplace data.

## Distribution
- BILL_OF_LADING_OR_WAYBILL: 15
- CARTA_PORTE: 15
- COMMERCIAL_INVOICE: 15
- PACKING_LIST: 15
- PEDIMENTO: 15
- UNKNOWN_OR_OUT_OF_DOMAIN: 35

Use grouped cross-validation by template_group. Do not send variations of the same group to both train and test. Create unseen template families for final evaluation.
