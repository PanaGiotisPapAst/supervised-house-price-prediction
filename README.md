# House Price Prediction with Ensemble Learning & Boosting

Predicting residential house prices using tree-based ensemble methods on the [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset (1,460 training samples, 80 features).

This was the final Supervised Learning assignment for the AI Data Factory bootcamp at the Athens University of Economics and Business (AUEB).

## What this covers

The notebook walks through the full pipeline from raw data to a Kaggle submission file:

**EDA & Preprocessing** — Distribution analysis, correlation heatmaps, log-transformation of the target variable (SalePrice), missing value imputation based on the data dictionary, and One-Hot Encoding.

**Feature Engineering** — Created composite features like TotalSF (total square footage across all floors), HouseAge, RemodAge, TotalBath, TotalPorchSF, and binary indicators (HasPool, HasGarage, etc.).

**Baseline Models** — Dummy Regressor (mean prediction) and Linear Regression as benchmarks.

**Model Training & Tuning** — Trained and tuned six models using 5-Fold Cross Validation:

| Model | Best CV RMSLE | Tuning Method |
|-------|--------------|---------------|
| Stacking Ensemble | **0.1244** | RidgeCV meta-learner |
| CatBoost | 0.1248 | Optuna (Bayesian) |
| LightGBM | 0.1302 | Coarse-to-Fine |
| XGBoost | 0.1312 | Grid Search |
| GBM | 0.1322 | Grid Search |
| Random Forest | 0.1439 | Grid Search |
| Decision Tree | 0.1819 | Grid Search |

Four hyperparameter optimization strategies were compared: Grid Search, Randomized Search, Coarse-to-Fine Search, and Bayesian Optimization (Optuna).

**Interpretability** — Feature importance analysis across all three boosting models, Permutation Importance, and SHAP analysis (summary + bar plots) for the best standalone model (CatBoost).

**Residual Analysis** — Identified systematic underestimation for high-value properties (>$400k), attributed to data sparsity in that price range.

## Results

The final Stacking Ensemble (CatBoost + XGBoost + LightGBM with Ridge meta-learner) achieved a **5-Fold CV RMSLE of 0.1244**.

The top three features driving predictions across all models were TotalSF, OverallQual, and GrLivArea.

## Tech stack

Python, Scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, Pandas, NumPy, Matplotlib, Seaborn

## Repository contents

```
├── house_prices.ipynb          # Full notebook with code and commentary
├── House_Prices_Report.pdf     # Written report (LaTeX)
├── submission.csv              # Kaggle submission file (1,459 predictions)
└── README.md
```
