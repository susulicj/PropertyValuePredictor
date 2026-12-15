from pandas import DataFrame


def iqr_analysis(df: DataFrame, cols_to_check: list = []):
    if cols_to_check == []:
        raise ValueError("cols_to_check must not be empty")

    iqr_summary = []
    iqr_stats = {}
    for col in cols_to_check:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = s[(s < lower) | (s > upper)]

        iqr_summary.append(
            {
                "column": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "outliers_count": len(outliers),
                "outliers_pct": round(len(outliers) / len(s) * 100, 2),
                "max_val": round(float(s.max()), 2),
            }
        )
        iqr_stats[col] = (q1, q3, iqr, lower, upper)  # Store the stats for each column

    return (
        DataFrame(iqr_summary).sort_values("outliers_pct", ascending=False),
        iqr_stats,
    )
