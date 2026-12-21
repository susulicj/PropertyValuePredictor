"""Preprocessing pipeline that repeats the notebook steps on raw X_train / y_train.

Every statistic (medians, skew direction, reflection max, outlier caps, scaler
mean/std, target-encoding averages) is learned in fit() on the training data only
and reused in transform() on validation/test data.

Column names are not hardcoded: pass them to the transformers
(or to make_preprocessor / make_model).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder


def _is_binary(series):
    return series.dropna().nunique() <= 2


def _numeric_columns(df):
    """Numeric columns that are not binary 0/1 flags."""
    return [
        c for c in df.select_dtypes(include="number").columns if not _is_binary(df[c])
    ]


def _binary_columns(df):
    return [c for c in df.select_dtypes(include="number").columns if _is_binary(df[c])]


class SchoolRankImputer(BaseEstimator, TransformerMixin):
    """Adds flag_column (1 = rank known, 0 = rank missing) and fills missing
    values of rank_column with train max * factor ("worse than every ranked school")."""

    def __init__(self, rank_column, flag_column, factor=1.1):
        self.rank_column = rank_column
        self.flag_column = flag_column
        self.factor = factor

    def fit(self, X, y=None):
        self.fill_value_ = X[self.rank_column].max() * self.factor
        return self

    def transform(self, X):
        X = X.copy()
        X[self.flag_column] = X[self.rank_column].notna().astype(int)
        X[self.rank_column] = X[self.rank_column].fillna(self.fill_value_)
        return X


class ColumnImputer(BaseEstimator, TransformerMixin):
    """Median for median_cols, most frequent value for mode_cols,
    median for any other numeric column that still has NaN."""

    def __init__(self, median_cols=(), mode_cols=()):
        self.median_cols = median_cols
        self.mode_cols = mode_cols

    def fit(self, X, y=None):
        self.fill_values_ = X.select_dtypes(include="number").median().to_dict()
        for col in self.median_cols:
            self.fill_values_[col] = X[col].median()
        for col in self.mode_cols:
            self.fill_values_[col] = X[col].mode().iloc[0]
        return self

    def transform(self, X):
        return X.fillna(self.fill_values_)


class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=list(self.columns), errors="ignore")


class SkewTransformer(BaseEstimator, TransformerMixin):
    """Finds skewed numeric columns in fit and log-transforms them.

    right skewed (skew > threshold):  log1p(x)
    left skewed  (skew < -threshold): log1p(max - x), max taken from train

    Works for X (DataFrame) and for the target y (used by TransformedTargetRegressor,
    which passes a 2D numpy array). inverse_transform undoes it.
    """

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def _to_frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X.copy(), True
        return pd.DataFrame(np.asarray(X, dtype=float)), False

    def fit(self, X, y=None):
        df, _ = self._to_frame(X)
        skewness = df[_numeric_columns(df)].skew()
        self.right_skewed_ = skewness[skewness > self.threshold].index.tolist()
        self.left_skewed_ = skewness[skewness < -self.threshold].index.tolist()
        self.reflect_max_ = df[self.left_skewed_].max()
        return self

    def transform(self, X):
        df, is_frame = self._to_frame(X)
        df[self.right_skewed_] = np.log1p(df[self.right_skewed_])
        df[self.left_skewed_] = np.log1p(
            (self.reflect_max_ - df[self.left_skewed_]).clip(lower=0)
        )
        return df if is_frame else df.to_numpy()

    def inverse_transform(self, X):
        df, is_frame = self._to_frame(X)
        df[self.right_skewed_] = np.expm1(df[self.right_skewed_]).clip(lower=0)
        df[self.left_skewed_] = self.reflect_max_ - np.expm1(df[self.left_skewed_])
        return df if is_frame else df.to_numpy()


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Clips columns. Bounds are learned in fit from train data.

    iqr_cols:        Q1 - 1.5*IQR, Q3 + 1.5*IQR
    percentile_cols: 1st and 99th percentile
    fixed_caps:      {col: (lower, upper)}, None = no limit on that side
    """

    def __init__(
        self,
        iqr_cols=(),
        percentile_cols=(),
        fixed_caps=None,
        iqr_factor=1.5,
        percentiles=(0.01, 0.99),
    ):
        self.iqr_cols = iqr_cols
        self.percentile_cols = percentile_cols
        self.fixed_caps = fixed_caps
        self.iqr_factor = iqr_factor
        self.percentiles = percentiles

    def fit(self, X, y=None):
        self.caps_ = {}
        for col in self.iqr_cols:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.caps_[col] = (q1 - self.iqr_factor * iqr, q3 + self.iqr_factor * iqr)
        for col in self.percentile_cols:
            lower, upper = X[col].quantile(list(self.percentiles))
            self.caps_[col] = (lower, upper)
        self.caps_.update(self.fixed_caps or {})
        return self

    def transform(self, X):
        X = X.copy()
        for col, (lower, upper) in self.caps_.items():
            X[col] = X[col].clip(lower=lower, upper=upper)
        return X


def make_preprocessor(
    rank_column,
    rank_flag_column,
    categorical_features,
    cols_to_drop=(),
    median_cols=(),
    mode_cols=(),
    domain_caps=None,
    iqr_cols=(),
    percentile_cols=(),
    skew_threshold=1.0,
):
    """X preprocessing in the same order as the notebook.

    domain_caps: {col: (lower, upper)} limits in original units (applied before the log)
    """
    categorical_features = list(categorical_features)

    target_encoding_pipeline = Pipeline(
        [
            (
                "target_encoder",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    cv=KFold(n_splits=5, shuffle=True, random_state=42),
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    scale_and_encode = ColumnTransformer(
        [
            ("numeric_scaling", StandardScaler(), _numeric_columns),
            (
                "target_categorical_encoding",
                target_encoding_pipeline,
                categorical_features,
            ),
            ("binary", "passthrough", _binary_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline(
        [
            ("school_rank", SchoolRankImputer(rank_column, rank_flag_column)),
            ("imputer", ColumnImputer(median_cols=median_cols, mode_cols=mode_cols)),
            ("drop", ColumnDropper(columns=cols_to_drop)),
            (
                "domain_caps",
                OutlierCapper(fixed_caps=domain_caps),
            ),  # za sobe se odsecaju outlieri pre transformacije, jer su oni u domenu, a ne outlieri
            ("skew", SkewTransformer(threshold=skew_threshold)),
            (
                "outliers",
                OutlierCapper(iqr_cols=iqr_cols, percentile_cols=percentile_cols),
            ),
            ("scale_and_encode", scale_and_encode),
        ]
    )


def make_model(estimator, preprocessor, skew_threshold=1.0, **preprocessor_params):
    """Preprocessing + model, with the target skew-transformed (log), scaled, and back.

    preprocessor_params are passed to make_preprocessor (column names etc.).
    fit takes y in AUD; predict returns AUD.
    """
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                (
                    "preprocessing",
                    preprocessor,
                ),
                ("model", estimator),
            ]
        ),
        transformer=Pipeline(
            [
                ("skew", SkewTransformer(threshold=skew_threshold)),
                ("scale", StandardScaler()),
            ]
        ),
        check_inverse=False,
    )
