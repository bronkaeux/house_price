"""Data loading, cleaning and feature engineering for the Ames house price data.

The cleaning rules come from the exploratory analysis in ``notebooks/01_eda.ipynb``.
Everything that depends on data statistics (medians, most frequent values,
one-hot categories) is learned inside a scikit-learn pipeline, so it is fitted
on the training folds only and nothing leaks from validation or test data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET = "SalePrice"

# Columns where a missing value means "the house has no such thing".
NONE_CATEGORICAL = [
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "FireplaceQu", "MasVnrType",
]
ZERO_NUMERIC = [
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "GarageArea", "GarageCars", "MasVnrArea",
]
# Mostly empty (80-99 % missing) and weakly related to price.
DROP_COLUMNS = ["Id", "PoolQC", "MiscFeature", "Alley", "Fence"]
# Near-duplicates of other features (corr > 0.8 with YearBuilt / GrLivArea).
REDUNDANT_COLUMNS = ["GarageYrBlt", "TotRmsAbvGrd"]

# Training rows removed as outliers after looking at the scatter plots.
OUTLIER_RULES = {
    "huge living area, low price": lambda d: (d.GrLivArea > 4000) & (d.SalePrice < 200_000),
    "huge garage, low price": lambda d: (d.GarageArea > 1200) & (d.SalePrice < 300_000),
    "wide lot, low price": lambda d: ((d.LotFrontage > 150) & (d.SalePrice < 100_000))
    | ((d.LotFrontage > 300) & (d.SalePrice < 300_000)),
    "large porch, low price": lambda d: (d.OpenPorchSF > 500) & (d.SalePrice < 100_000),
    "basement > 3000 sq ft": lambda d: d.TotalBsmtSF > 3000,
    "price > 700k": lambda d: d.SalePrice > 700_000,
    "14 rooms": lambda d: d.TotRmsAbvGrd == 14,
    "veneer > 1300 sq ft": lambda d: d.MasVnrArea > 1300,
    "lot > 100k sq ft": lambda d: d.LotArea > 100_000,
    "BsmtFinSF2 > 1400": lambda d: d.BsmtFinSF2 > 1400,
    "MiscVal > 8000": lambda d: d.MiscVal > 8000,
    "LowQualFinSF > 600": lambda d: d.LowQualFinSF > 600,
}


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the Kaggle train and test tables."""
    return pd.read_csv(raw_dir / "train.csv"), pd.read_csv(raw_dir / "test.csv")


def remove_outliers(train: pd.DataFrame) -> pd.DataFrame:
    """Drop the outlier rows listed in ``OUTLIER_RULES`` (training data only)."""
    mask = pd.Series(False, index=train.index)
    for rule in OUTLIER_RULES.values():
        mask |= rule(train).fillna(False)
    return train.loc[~mask].reset_index(drop=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill structural missing values and add engineered features.

    Uses only per-row logic, so it is safe to apply to train and test alike.
    """
    df = df.copy()
    df = df.drop(columns=[c for c in DROP_COLUMNS + REDUNDANT_COLUMNS if c in df])

    df[NONE_CATEGORICAL] = df[NONE_CATEGORICAL].fillna("None")
    df[ZERO_NUMERIC] = df[ZERO_NUMERIC].fillna(0)
    # MSSubClass is a dwelling-type code, not a quantity.
    df["MSSubClass"] = df["MSSubClass"].astype(str)

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["TotalPorchSF"] = (
        df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
        + df["ScreenPorch"] + df["WoodDeckSF"]
    )
    return df


def make_dataset(raw_dir: Path = RAW_DIR):
    """Return ``X``, log-target ``y``, ``X_test`` and test ids ready for modelling.

    The target is ``log1p(SalePrice)`` because Kaggle scores RMSE on log prices
    and the raw price is right-skewed.
    """
    train, test = load_raw(raw_dir)
    train = remove_outliers(train)
    y = np.log1p(train[TARGET])
    X = clean(train.drop(columns=TARGET))
    X_test = clean(test)
    return X, y, X_test, test["Id"]


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Impute what is left (median / most frequent) and one-hot encode categoricals."""
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale:
        numeric_steps.append(StandardScaler())
    return ColumnTransformer(
        [
            ("num", make_pipeline(*numeric_steps), make_column_selector(dtype_include="number")),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False),
                ),
                make_column_selector(dtype_exclude="number"),
            ),
        ]
    )
