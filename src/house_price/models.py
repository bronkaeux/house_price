"""Candidate models, each wrapped in the same preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from .preprocessing import make_preprocessor

SEED = 42
ALPHAS = np.logspace(-4, 2, 40)


def get_models() -> dict[str, object]:
    """Return named pipelines. Hyperparameters are modest, hand-tuned defaults."""
    linear = make_preprocessor(scale=True)
    trees = make_preprocessor(scale=False)
    return {
        "Ridge": make_pipeline(clone(linear), RidgeCV(alphas=np.logspace(-1, 3, 40))),
        "Lasso": make_pipeline(clone(linear), LassoCV(alphas=ALPHAS, max_iter=50_000, random_state=SEED)),
        "ElasticNet": make_pipeline(
            clone(linear),
            ElasticNetCV(alphas=ALPHAS, l1_ratio=[0.1, 0.5, 0.9], max_iter=50_000, random_state=SEED),
        ),
        "SVR": make_pipeline(clone(linear), SVR(C=2.0, epsilon=0.01, gamma=0.0005)),
        "RandomForest": make_pipeline(
            clone(trees), RandomForestRegressor(n_estimators=500, max_features=0.33, n_jobs=-1, random_state=SEED)
        ),
        "GradientBoosting": make_pipeline(
            clone(trees),
            GradientBoostingRegressor(
                n_estimators=2000, learning_rate=0.02, max_depth=4, subsample=0.8,
                max_features="sqrt", loss="huber", random_state=SEED,
            ),
        ),
        "XGBoost": make_pipeline(
            clone(trees),
            XGBRegressor(
                n_estimators=2000, learning_rate=0.02, max_depth=3, subsample=0.8,
                colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=-1,
            ),
        ),
        "LightGBM": make_pipeline(
            clone(trees),
            LGBMRegressor(
                n_estimators=2000, learning_rate=0.02, num_leaves=8, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.5, random_state=SEED, verbose=-1,
            ),
        ),
        "CatBoost": make_pipeline(
            clone(trees),
            CatBoostRegressor(
                iterations=3000, learning_rate=0.03, depth=5, l2_leaf_reg=2,
                random_seed=SEED, verbose=False, allow_writing_files=False,
            ),
        ),
    }


class AveragingEnsemble(BaseEstimator, RegressorMixin):
    """Plain average of several fitted pipelines' predictions (in log space)."""

    def __init__(self, models: dict[str, object]):
        self.models = models

    def fit(self, X, y):
        self.fitted_ = {name: clone(m).fit(X, y) for name, m in self.models.items()}
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.fitted_.values()], axis=0)


def cv_folds() -> KFold:
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def evaluate(models: dict[str, object], X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold predictions for every model on the same 5 folds.

    Returns a results table (RMSE on log price, i.e. RMSLE, mean and std over
    folds) and the out-of-fold predictions, so ensembles can be scored without
    refitting.
    """
    folds = cv_folds()
    oof = pd.DataFrame(index=y.index)
    rows = []
    for name, model in models.items():
        oof[name] = cross_val_predict(model, X, y, cv=folds, n_jobs=1)
        per_fold = [rmse(y.iloc[val], oof[name].iloc[val]) for _, val in folds.split(X)]
        rows.append({"model": name, "cv_rmsle": np.mean(per_fold), "cv_std": np.std(per_fold)})
    results = pd.DataFrame(rows).sort_values("cv_rmsle").reset_index(drop=True)
    return results, oof
