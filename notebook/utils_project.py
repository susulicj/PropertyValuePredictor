import pandas as pd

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