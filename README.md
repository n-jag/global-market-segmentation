# Global Market Segmentation from Country Transactions

Revised, reproducible version of my MA981 (University of Essex) data-science dissertation: segmenting markets/customers of an online retailer and predicting whether an order is **international (ROW) or UK** from the basket alone.

**Headline:** the original ~95 % accuracy came from ID leakage. With customer-grouped validation and new features the final ensemble reaches **ROC-AUC 0.858 / PR-AUC 0.559** on unseen customers (0.806 / 0.435 on future new customers).

Full write-up: [`docs/REPORT.md`](docs/REPORT.md)

## Learning path (run in order)
| Notebook | What you learn |
|---|---|
| `01_data_understanding_eda` | schema, cleaning audit, imbalance, why IDs are dangerous |
| `02_leakage_audit_of_original` | reproduces the original pipeline and shows exactly why it was wrong (2x2 experiment) |
| `03_cleaning_and_features` | order-level feature engineering, univariate signal |
| `04_market_segmentation` | country clustering + RFM customer clustering, k selection, stability, χ² link to UK/ROW |
| `05_baselines_and_imbalance` | grouped CV, 8 models, feature ablation, SMOTE vs weights, PCA revisited |
| `06_tuning_ensembles_final_evaluation` | random search, ensemble, threshold, hold-out + bootstrap CIs, temporal validation |
| `07_interpretation_and_error_analysis` | permutation importance, SHAP, calibration, errors by country, learning curve |

## Quick start (uses [uv](https://docs.astral.sh/uv/))
```bash
uv sync                          # creates .venv and installs exact versions from uv.lock
# put sales_transaction.csv in data/raw/  (see data/README.md)
uv run pytest                    # leakage guard-rails
uv run jupyter lab               # open notebooks/ in order
uv run python scripts/run_all.py # or re-run everything (tuning takes ~1 h on 2 cores)
```
Prefer pip? `pip install -r requirements.txt` still works.

Layout: `src/gms/` reusable code (data, features, modeling, evaluation, segmentation) · `notebooks/` · `reports/{figures,tables}` · `models/` (saved ensemble, git-ignored) · `docs/REPORT.md`.

## What was fixed / added vs the original
Leakage (IDs, row split) removed · full year not one month · order-level features + product-mix TF-IDF · PR-AUC instead of accuracy · SMOTE only inside pipelines (then dropped as unhelpful) · PCA done correctly (and shown not to help) · tuning re-evaluated on a hold-out · bootstrap CIs and paired tests · temporal validation · LightGBM, HistGB, Extra Trees, Logistic Regression and ensemble added · real segmentation (country + RFM) · SHAP/calibration/error analysis · unit tests.
