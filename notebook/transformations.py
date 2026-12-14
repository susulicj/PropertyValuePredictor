import numpy as np
from pandas import DataFrame

def _log1p(y):
  return np.log1p(y)

def transform_column(df: DataFrame, column: str, func) -> DataFrame:
    """Return a copy of df with `column` computed row by row.

    func: a lambda, a named function taking a row (Series), or a key in ROW_FUNCS.
    """
    if not callable(func):
        raise ValueError(f"{func!r} is not callable or a known function name")

    df = df.copy()
    df[column] = df.apply(func, axis=1)
    return df
