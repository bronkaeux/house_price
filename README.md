# House price prediction (Ames, Iowa)

Predicting residential sale prices from 79 house characteristics, built for the Kaggle competition
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

**Stack:** Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib/seaborn.

## Results

All models use the same preprocessing pipeline and the same 5-fold cross-validation (fixed seed).
The metric is RMSE on `log1p(SalePrice)`, the metric Kaggle uses (RMSLE). Lower is better.

| Model | CV RMSLE | ± std |
|---|---|---|
| **Ensemble** (ElasticNet + Lasso + Ridge + GradientBoosting) | **0.1061** | |
| ElasticNet | 0.1085 | 0.0051 |
| Lasso | 0.1086 | 0.0048 |
| Ridge | 0.1095 | 0.0061 |
| GradientBoosting | 0.1100 | 0.0053 |
| CatBoost | 0.1106 | 0.0035 |
| XGBoost | 0.1112 | 0.0041 |
| SVR | 0.1144 | 0.0080 |
| LightGBM | 0.1156 | 0.0060 |
| RandomForest | 0.1281 | 0.0064 |

The full table is in [`reports/cv_results.csv`](reports/cv_results.csv). The ensemble's out-of-fold mean absolute error is about **$12,300** on a median price of $163,000.

**Kaggle public leaderboard: 0.12735 RMSLE** for the ensemble submission.
An earlier, less reproducible version of this project (a single CatBoost on raw prices) scored 0.12652, so the
restructuring mainly bought reproducibility and an honest validation setup rather than a better leaderboard score.
Cross-validation scores here are measured after removing training outliers, which is why they are lower than the leaderboard score.

## Key findings

* **Overall quality and total living area drive the price.** They are the top features for every model, followed by house age, garage size and number of bathrooms.
* **The log transform matters more than the model choice.** Prices are right-skewed; on `log1p(SalePrice)` the relationship is close to linear, so regularised linear models (ElasticNet, Lasso) match or beat gradient boosting on this small (~1,400 rows) dataset.
* **Most missing values are not really missing.** A blank `GarageType` or `BsmtQual` means the house has no garage or basement, so these are filled with `"None"`/`0` instead of being imputed.
* **A few outliers distort linear fits**, e.g. very large houses sold cheaply (partial sales). 23 such training rows are removed; test rows are never touched.
* **Blending different model families helps:** linear models and boosting make different errors (error correlation ≈ 0.86), and their average beats any single model.

## Approach

1. **EDA** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): target distribution, correlations, outliers, missing values.
2. **Preprocessing** ([`src/house_price/preprocessing.py`](src/house_price/preprocessing.py)):
   outlier removal, structural fills, dropping mostly empty and redundant columns, new features
   (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `TotalPorchSF`).
   Everything learned from data (medians, most frequent values, one-hot categories, scaling) sits inside a
   scikit-learn `Pipeline`, so it is fitted on training folds only and does not leak.
3. **Modelling** ([`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb), [`src/house_price/models.py`](src/house_price/models.py)):
   9 models compared on identical folds, an averaging ensemble of the 4 best, error analysis and feature importance.

## Project structure

```
├── data/raw/              Kaggle data: train.csv, test.csv, data_description.txt
├── notebooks/
│   ├── 01_eda.ipynb       exploratory analysis and cleaning decisions
│   └── 02_modeling.ipynb  model comparison, ensemble, error analysis
├── reports/cv_results.csv cross-validation results
├── src/house_price/
│   ├── preprocessing.py   loading, cleaning, feature engineering, sklearn preprocessor
│   ├── models.py          model zoo, ensemble, cross-validation
│   └── train.py           end-to-end script: CV table + Kaggle submission
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.house_price.train  # ~1-2 min: prints the CV table, writes submissions/submission.csv
jupyter notebook notebooks/      # or open the notebooks
```

## Data

The data is the Ames Housing dataset compiled by Dean De Cock
([Journal of Statistics Education, 2011](https://doi.org/10.1080/10691898.2011.11889627)),
as distributed by Kaggle for the competition above. It is included in `data/raw/` for convenience and
remains subject to the [competition's rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules);
you can also download it from the competition page. The MIT license of this repository covers the code only.
