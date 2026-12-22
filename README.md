# Demographic and Subgroup Performance Reporting in Machine Learning Clinical Prediction Models

Data and code for the cross-sectional study of 541 machine learning clinical prediction models published from April 16, 2024, to June 30, 2026.

| File | Contents |
|---|---|
| `equity_items.csv` | One row per model (542 rows; 541 analyzed) |
| `equity_codebook.csv` | Items, definitions, values and decision rules |
| `equity_analysis.py` | Computes all results; writes `equity_results.json` |

```
pip install -r requirements.txt
python equity_analysis.py
```
