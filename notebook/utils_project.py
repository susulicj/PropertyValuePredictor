import pandas as pd
import numpy as np
import itertools
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

def month_year_to_decimal(value: str) -> float:
    """Convert 'MM-YYYY' to a decimal year, e.g. '11-2015' -> 2015.8333"""
    month_str, year_str = value.strip().split("-")
    month, year = int(month_str), int(year_str)
    if not 1 <= month <= 12:
        raise ValueError(f"Invalid month in '{value}'")
    return year + (month - 1) / 12



def get_column_types(df: pd.DataFrame, should_print: bool = False, exclude: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) of a DataFrame."""
    data = df.drop(columns=exclude or [])
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = data.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    if should_print:
        print("Numeričke promenljive:")
        print(numeric_columns)

        print("\nKategoričke promenljive:")
        print(categorical_columns)

    return numeric_columns, categorical_columns


def plot_boxplot(data, column, title=None, xlabel=None, figsize=(10, 4),
                 thousands_sep=True, color=None):
    fig, ax = plt.subplots(figsize=figsize)

    sns.boxplot(x=data[column], ax=ax, color=color)

    if thousands_sep:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(x):,}'))

    ax.set_title(title or f"Boxplot of {column}")
    ax.set_xlabel(xlabel or column)

    fig.tight_layout()
    plt.show()


def plot_boxplot_series(series, title=None, xlabel=None, figsize=(10, 4),
                        thousands_sep=True, color=None):
    fig, ax = plt.subplots(figsize=figsize)

    sns.boxplot(x=series, ax=ax, color=color)

    if thousands_sep:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(x):,}'))

    name = series.name or "values"
    ax.set_title(title or f"Boxplot of {name}")
    ax.set_xlabel(xlabel or name)

    fig.tight_layout()
    plt.show()


















