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

def extract_date_features(value):
    """Extract sale year and month from decimal year."""

    if pd.isna(value):
        return pd.Series({
            "SALE_YEAR": np.nan,
            "SALE_MONTH": np.nan
        })

    year = int(value)
    decimal_part = value - year

    month = int(round(decimal_part * 12)) + 1

    if month > 12:
        month = 12

    return pd.Series({
        "SALE_YEAR": year,
        "SALE_MONTH": month
    })
    
def compute_metrics(y_true, y_pred):
  y_true = np.asarray(y_true, dtype=float)
  y_pred = np.asarray(y_pred, dtype=float)

  mse = mean_squared_error(y_true, y_pred)
  mask = y_true != 0
  med_pct = (
      np.median(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]) * 100
      if np.any(mask)
      else np.nan
  )
  return {
      "MAE": mean_absolute_error(y_true, y_pred),
      "MSE": mse,
      "RMSE": np.sqrt(mse),
      "Med_pct": med_pct,
      "R2": r2_score(y_true, y_pred),
  }


def make_pipeline(estimator):
  return Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("model", estimator),
  ])


def _log1p(y):
  return np.log1p(y)


def _expm1_clipped(z):
  # clip da predikcija u log prostoru ne ode ispod 0 (cena >= 0)
  return np.expm1(np.clip(z, 0, None))


def _clip_zero(y):
  return np.clip(y, 0, None)

def _identity(y):
  return y

def build_estimator(base_pipeline, log_target):
  if log_target:
    return TransformedTargetRegressor(
        regressor=clone(base_pipeline),
        func=_log1p,
        inverse_func=_expm1_clipped,
        check_inverse=False,
    )
  return TransformedTargetRegressor(
      regressor=clone(base_pipeline),
      func=_identity,          # bilo: None
      inverse_func=_clip_zero,
      check_inverse=False,
  )


def get_splitter(cv_type, n_splits=5, random_state=42):
  if cv_type == "kfold":
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
  if cv_type == "group":
    return GroupKFold(n_splits=n_splits)
  raise ValueError("cv_type mora biti 'kfold' ili 'group'")


def diagnose(mean_val_mae, gap_mae, tr_r2, val_r2):
  if mean_val_mae > 100000 and gap_mae < 15000:
    return "Underfitting"
  if gap_mae > 20000 or (tr_r2 - val_r2) > 0.06:
    return "Overfitting"
  return "Zdrav balans"


# ==========================================
# 2. GLAVNA FUNKCIJA
# ==========================================
def evaluate_models(
    models,
    X,
    y,
    cv_type="kfold",       # "kfold" ili "group"
    log_target=True,       # True -> trenira nad log1p(y), metrike u AUD
    groups=None,           # obavezno za cv_type="group" (npr. df.loc[X.index, "SUBURB"])
    n_splits=5,
    random_state=42,
):
  if cv_type == "group" and groups is None:
    raise ValueError("Za cv_type='group' moraš proslediti groups.")

  splitter = get_splitter(cv_type, n_splits, random_state)
  groups_arr = np.asarray(groups) if groups is not None else None
  split_iter_args = (X, y, groups_arr) if cv_type == "group" else (X, y)

  # splitovi se računaju jednom, pa svi modeli vide ISTE foldove
  splits = list(splitter.split(*split_iter_args))

  rows = []
  for name, base in models.items():
    tr, va = [], []
    for tr_idx, va_idx in splits:
      X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
      y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

      model = build_estimator(base, log_target)
      model.fit(X_tr, y_tr)

      tr.append(compute_metrics(y_tr, model.predict(X_tr)))
      va.append(compute_metrics(y_va, model.predict(X_va)))

    tr_df, va_df = pd.DataFrame(tr), pd.DataFrame(va)
    gap = va_df["MAE"].mean() - tr_df["MAE"].mean()

    rows.append({
        "Model": name,
        "CV": cv_type,
        "Log target": log_target,
        "Train MAE": tr_df["MAE"].mean(),
        "Val MAE": va_df["MAE"].mean(),
        "Val MAE std": va_df["MAE"].std(ddof=0),
        "Val - Train": gap,
        "Val RMSE": va_df["RMSE"].mean(),
        "Val Med %": va_df["Med_pct"].mean(),
        "Train R2": tr_df["R2"].mean(),
        "Val R2": va_df["R2"].mean(),
        "Dijagnoza": diagnose(
            va_df["MAE"].mean(), gap, tr_df["R2"].mean(), va_df["R2"].mean()
        ),
    })

  return pd.DataFrame(rows).sort_values("Val MAE").reset_index(drop=True)


def run_experiments(models, X, y, groups,
                    cv_types=("kfold", "group"),
                    log_options=(True, False)):
  """Pokreće sve kombinacije i vraća jednu tabelu za poređenje."""
  results = []
  for cv_type, log_target in itertools.product(cv_types, log_options):
    print(f"-> cv={cv_type}, log_target={log_target}")
    results.append(
        evaluate_models(models, X, y, cv_type=cv_type,
                        log_target=log_target, groups=groups)
    )
  return pd.concat(results, ignore_index=True)


# ==========================================
# 3. TUNING (isti parametri kao gore)
# ==========================================
def tune_hgb(X, y, cv_type="kfold", log_target=True, groups=None,
             n_iter=20, n_splits=5, random_state=42):
  base = make_pipeline(HistGradientBoostingRegressor(random_state=random_state))
  est = build_estimator(base, log_target)

  # u TransformedTargetRegressor-u pipeline je u atributu "regressor"
  p = "regressor__model__"
  param_distributions = {
      p + "learning_rate": uniform(0.02, 0.15),
      p + "max_iter": randint(100, 400),
      p + "max_leaf_nodes": randint(15, 63),
      p + "min_samples_leaf": randint(10, 60),
      p + "l2_regularization": uniform(0.0, 5.0),
  }

  search = RandomizedSearchCV(
      estimator=est,
      param_distributions=param_distributions,
      n_iter=n_iter,
      scoring="neg_mean_absolute_error",  # sada MAE u AUD, ne u log prostoru
      cv=get_splitter(cv_type, n_splits, random_state),
      random_state=random_state,
      n_jobs=-1,
  )
  if cv_type == "group":
    search.fit(X, y, groups=np.asarray(groups))
  else:
    search.fit(X, y)
  return search
