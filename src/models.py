"""统一预处理、固定候选模型及需求估计的评价指标。"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


class NonNegativeRegressor(RegressorMixin, BaseEstimator):
    """训练、交叉验证和测试统一使用非负预测。"""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.maximum(0, self.estimator_.predict(X))


def make_preprocessor():
    """嵌入 Pipeline，各折仅使用训练段拟合编码与标准化参数。"""
    return ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL,
        ),
        ("numeric", StandardScaler(), NUMERIC),
    ])


def make_pipeline(estimator):
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", NonNegativeRegressor(estimator)),
    ])


def model_specs(seed=42):
    """返回测试评价前固定的三种模型和 13 组候选参数。"""
    return {
        "Ridge": (
            make_pipeline(Ridge()),
            {"model__estimator__alpha": [0.1, 10.0, 100.0]},
        ),
        "RandomForest": (
            make_pipeline(RandomForestRegressor(
                n_estimators=150, random_state=seed, n_jobs=2,
            )),
            {
                "model__estimator__max_depth": [12, None],
                "model__estimator__min_samples_leaf": [2, 8],
            },
        ),
        "HistGradientBoosting": (
            make_pipeline(HistGradientBoostingRegressor(
                max_iter=250,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=seed,
            )),
            {
                "model__estimator__learning_rate": [0.04, 0.08, 0.12],
                "model__estimator__max_leaf_nodes": [15, 31],
            },
        ),
    }


def dummy_pipeline():
    return make_pipeline(DummyRegressor(strategy="mean"))


def interpretable_metrics(y_true, y_prediction):
    """累计相对绝对误差、固定容差内比例及带符号的平均偏差。

    WAPE 与容差内比例的单位为百分比；mean_bias 为次/小时。
    容差固定为绝对误差不超过 50、100 次/小时，不对预测取整。
    """
    actual = np.asarray(y_true, dtype=float)
    estimated = np.asarray(y_prediction, dtype=float)
    if actual.ndim != 1 or actual.shape != estimated.shape or actual.size == 0:
        raise ValueError("真实值与预测值应为等长且非空的一维数组。")
    if not np.isfinite(actual).all() or not np.isfinite(estimated).all():
        raise ValueError("真实值与预测值必须为有限数值。")
    total_demand = actual.sum()
    if total_demand <= 0:
        raise ValueError("WAPE需要评价期总需求大于零。")
    error = estimated - actual
    absolute_error = np.abs(error)
    return {
        "WAPE_pct": float(absolute_error.sum() / total_demand * 100),
        "within_50_pct": float((absolute_error <= 50).mean() * 100),
        "within_100_pct": float((absolute_error <= 100).mean() * 100),
        "mean_bias": float(error.mean()),
    }


def regression_metrics(y, pred):
    """统一评价口径；RMSE、MAE 和 mean_bias 的单位为次/小时。"""
    intuitive = interpretable_metrics(y, pred)
    return {
        "RMSE": float(root_mean_squared_error(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
        **intuitive,
    }
