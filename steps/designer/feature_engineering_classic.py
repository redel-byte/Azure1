import numpy as np
import pandas as pd


TIME = "Datetime"
TARGET = "PJME_MW"
FEATURES = [
    "Hour", "DayOfWeek", "Month", "Quarter", "Year", "DayOfYear", "IsWeekend",
    "Hour_sin", "Hour_cos", "Week_sin", "Week_cos", "Year_sin", "Year_cos",
]


def azureml_main(dataframe1=None, dataframe2=None):
    if dataframe1 is None or TIME not in dataframe1.columns:
        raise ValueError("The input must contain a Datetime column.")

    rows = dataframe1.copy()
    rows[TIME] = pd.to_datetime(rows[TIME], errors="coerce")
    if rows[TIME].isna().any():
        raise ValueError("Every row must contain a valid Datetime.")
    if TARGET in rows.columns:
        rows = rows.sort_values(TIME, kind="mergesort")

    timestamp = rows[TIME].dt
    rows["Hour"] = timestamp.hour
    rows["DayOfWeek"] = timestamp.dayofweek
    rows["Month"] = timestamp.month
    rows["Quarter"] = timestamp.quarter
    rows["Year"] = timestamp.year
    rows["DayOfYear"] = timestamp.dayofyear
    rows["IsWeekend"] = (rows["DayOfWeek"] >= 5).astype("int64")

    year_days = np.where(timestamp.is_leap_year, 366, 365)
    for name, position, period in (
        ("Hour", rows["Hour"], 24),
        ("Week", rows["DayOfWeek"], 7),
        ("Year", rows["DayOfYear"] - 1, year_days),
    ):
        angle = 2 * np.pi * position / period
        rows[f"{name}_sin"] = np.sin(angle)
        rows[f"{name}_cos"] = np.cos(angle)

    columns = [TIME, *FEATURES]
    if TARGET in rows.columns:
        columns.append(TARGET)
    return rows[columns].reset_index(drop=True),
