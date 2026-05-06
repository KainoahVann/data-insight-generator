import numpy as np
import pandas as pd

from config import OUTLIER_IQR_MULTIPLIER, MAX_CORRELATIONS, TOP_CATEGORICAL_VALUES


# Public entry-point
def analyze_csv(df: pd.DataFrame) -> dict:

    report: dict = {}

    report.update(_shape_summary(df))
    report.update(_missing_summary(df))
    report.update(_column_types(df))
    report.update(_numeric_stats(df, report["numeric_columns"]))
    report.update(_categorical_stats(df, report["categorical_columns"]))
    report.update(_correlations(df, report["numeric_columns"]))

    return report


# Private helpers

def _shape_summary(df: pd.DataFrame) -> dict:
    return {
        "row_count":    int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns":      list(df.columns),
    }


def _missing_summary(df: pd.DataFrame) -> dict:
    missing = df.isnull().sum()
    total   = int(missing.sum())
    cols_affected = int((missing > 0).sum())

    return {
        "missing_values": {
            col: int(missing[col]) for col in df.columns if missing[col] > 0
        },
        "missing_value_summary": (
            f"{total} missing values across {cols_affected} column(s)"
            if total > 0 else "No missing values detected"
        ),
    }


def _column_types(df: pd.DataFrame) -> dict:
    return {
        "numeric_columns":     df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=["object", "category"]).columns.tolist(),
    }


def _numeric_stats(df: pd.DataFrame, numeric_cols: list) -> dict:
    stats: dict = {}

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        q1  = series.quantile(0.25)
        q3  = series.quantile(0.75)
        iqr = q3 - q1
        fence_lo = q1 - OUTLIER_IQR_MULTIPLIER * iqr
        fence_hi = q3 + OUTLIER_IQR_MULTIPLIER * iqr

        stats[col] = {
            "mean":          round(float(series.mean()),   4),
            "median":        round(float(series.median()), 4),
            "std_dev":       round(float(series.std()),    4),
            "min":           round(float(series.min()),    4),
            "max":           round(float(series.max()),    4),
            "q1":            round(float(q1),              4),
            "q3":            round(float(q3),              4),
            "iqr":           round(float(iqr),             4),
            "count":         int(series.count()),
            "outlier_count": int(((series < fence_lo) | (series > fence_hi)).sum()),
            "skewness":      round(float(series.skew()), 4) if len(series) > 2 else None,
        }

    return {"numeric_stats": stats}


def _categorical_stats(df: pd.DataFrame, categorical_cols: list) -> dict:
    stats: dict = {}

    for col in categorical_cols:
        series = df[col].dropna()
        vc = series.value_counts()

        stats[col] = {
            "unique_count":      int(series.nunique()),
            "most_common":       str(vc.index[0]) if not vc.empty else "N/A",
            "most_common_count": int(vc.iloc[0])  if not vc.empty else 0,
            "top_5_values":      {str(k): int(v) for k, v in vc.head(TOP_CATEGORICAL_VALUES).items()},
        }

    return {"categorical_stats": stats}


def _correlations(df: pd.DataFrame, numeric_cols: list) -> dict:
    if len(numeric_cols) < 2:
        return {"top_correlations": []}

    corr_matrix = df[numeric_cols].corr()
    pairs = []

    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            val = corr_matrix.loc[numeric_cols[i], numeric_cols[j]]
            if not np.isnan(val):
                pairs.append({
                    "col_a":       numeric_cols[i],
                    "col_b":       numeric_cols[j],
                    "correlation": round(float(val), 4),
                    "strength":    _interpret_correlation(val),
                })

    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return {"top_correlations": pairs[:MAX_CORRELATIONS]}


def _interpret_correlation(r: float) -> str:
    r = abs(r)
    if r >= 0.9:   return "very strong"
    elif r >= 0.7: return "strong"
    elif r >= 0.5: return "moderate"
    elif r >= 0.3: return "weak"
    else:          return "negligible"