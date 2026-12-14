import numpy as np
from pandas import DataFrame


def _log1p(y):
    return np.log1p(y)


# def transform_column(df: DataFrame, column: str, func) -> DataFrame:
#     """Return a copy of df with `column` computed row by row.

#     func: a lambda, a named function taking a row (Series), or a key in ROW_FUNCS.
#     """
#     if not callable(func):
#         raise ValueError(f"{func!r} is not callable or a known function name")

#     df = df.copy()
#     df[column] = df.apply(func, axis=1)
#     return df


def find_skewed_columns(df, columns, threshold=1):
    """Return (right_skewed, left_skewed) column lists, using skew > threshold and < -threshold."""
    skewness = df[columns].skew()
    right_skewed = skewness[skewness > threshold].index.tolist()
    left_skewed = skewness[skewness < -threshold].index.tolist()
    return right_skewed, left_skewed


def log_transform_skewed(df, right_skewed, left_skewed, reflect_max=None):
    """Log-transform skewed columns. Returns (new_df, reflect_max).

    right_skewed: log1p(x)
    left_skewed:  log1p(max - x)  (reflected first, so the log reduces the skew)

    Train: call without reflect_max, keep the returned reflect_max.
    Test:  pass that reflect_max so the test set uses the train maximums.
    """
    df = df.copy()

    if reflect_max is None:
        reflect_max = df[left_skewed].max()

    df[right_skewed] = np.log1p(df[right_skewed])
    df[left_skewed] = np.log1p((reflect_max - df[left_skewed]).clip(lower=0))

    return df, reflect_max


def transform_column(df, column, transformer, source=None):
    if not callable(transformer):
        raise ValueError(f"{transformer!r} is not callable or a known function name")

    df = df.copy()
    if source is not None:
        df[column] = df[source].map(transformer)  # transformer takes one value
    else:
        df[column] = df.apply(transformer, axis=1)  # transformer takes a row
    return df


def find_skewed_columns(df, columns, threshold=1):
    """Return (right_skewed, left_skewed) column lists, using skew > threshold and < -threshold."""
    skewness = df[columns].skew()
    right_skewed = skewness[skewness > threshold].index.tolist()
    left_skewed = skewness[skewness < -threshold].index.tolist()
    return right_skewed, left_skewed


def log_transform_skewed(df, right_skewed, left_skewed, reflect_max=None):
    """Log-transform skewed columns. Returns (new_df, reflect_max).

    right_skewed: log1p(x)
    left_skewed:  log1p(max - x)  (reflected first, so the log reduces the skew)

    Train: call without reflect_max, keep the returned reflect_max.
    Test:  pass that reflect_max so the test set uses the train maximums.
    """
    df = df.copy()

    if reflect_max is None:
        reflect_max = df[left_skewed].max()

    df[right_skewed] = np.log1p(df[right_skewed])
    df[left_skewed] = np.log1p((reflect_max - df[left_skewed]).clip(lower=0))

    return df, reflect_max
