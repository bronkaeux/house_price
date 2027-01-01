# House price prediction (Kaggle: House Prices - Advanced Regression Techniques)

My solution for the Kaggle competition
[House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques):
predict the sale price of a house in Ames, Iowa from 79 features (area, quality, year built, garage, basement, etc.).

**Best result: 0.12652 RMSLE on the Kaggle public leaderboard (CatBoost).**

**Tools:** Python, pandas, matplotlib, seaborn, scikit-learn, XGBoost, CatBoost.

## What I did

1. **EDA and data cleaning** ([`01_eda_and_cleaning`](notebooks/01_eda_and_cleaning.ipynb))
   * looked at how each feature relates to the price and removed outliers in the training data
     (for example, very big houses with a very low price);
   * filled missing values: in most columns a missing value means "the house does not have it"
     (no basement, no garage, no fireplace), so I filled them with `None` or `0`;
     `LotFrontage` is filled with the mean for the neighbourhood;
   * removed columns that are almost empty (`PoolQC`, `MiscFeature`, `Alley`, `Fence`);
   * saved two versions of the cleaned data: `cleaned_df.csv` and `cleaned_df_2.csv`
     (the second one without `GarageYrBlt` and `TotRmsAbvGrd`, which strongly correlate with other features).
2. **Models** (one notebook per model): linear models (Ridge, Lasso, ElasticNet), SVR, decision tree,
   random forest, AdaBoost, gradient boosting, XGBoost, CatBoost and CatBoost on PCA components.
   For most of them I tuned the parameters with `GridSearchCV`, then trained the final model on all
   training data and sent the predictions to Kaggle.

## Results on Kaggle

The score is RMSLE (root mean squared error between the logarithms of the real and predicted price), lower is better.
The prediction files are in [`preds/`](preds); the number in the file name is the score.
The CatBoost notebook was updated after the submission (the final model now uses the parameters chosen by `GridSearchCV`),
so its new predictions differ slightly from `preds/12652_cat.csv`.

| Model | Kaggle score |
|---|---|
| **CatBoost** | **0.12652** |
| Gradient boosting | 0.13549 |
| XGBoost | 0.14919 |
| CatBoost + PCA (200 components) | 0.15056 |
| Random forest | 0.18095 |
| AdaBoost | 0.19552 |
| SVR | 0.19941 |

## Conclusions

* Boosting models (CatBoost, gradient boosting, XGBoost) work best on this data.
* The features most correlated with the price are overall quality (`OverallQual`) and living area (`GrLivArea`).
* PCA did not help CatBoost: the score got worse.
* What I would do next: train on `log(SalePrice)` (the competition metric is on the log of the price),
  compare models with cross-validation on the same folds, and average the best models.

## Project structure

```
├── data/
│   ├── raw/          train.csv, test.csv, data_description.txt (from Kaggle)
│   └── processed/    cleaned data, created by 01_eda_and_cleaning
├── notebooks/        01 - EDA and cleaning, 02-12 - models
├── preds/            predictions that were sent to Kaggle
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `notebooks/01_eda_and_cleaning.ipynb` first: it creates the files in `data/processed/`.
After that any model notebook can be run. Every notebook saves its predictions to `submissions/` (not stored in git).

## Data

The Ames Housing dataset by Dean De Cock, as provided by Kaggle for this competition. It is included in `data/raw/`
for convenience and is subject to the [competition rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules).
The MIT license of this repository covers the code only.
