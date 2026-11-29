import pandas as pd
import numpy as np


def azureml_main(dataframe1=None, dataframe2=None):

    df = dataframe1.copy()

    df["Datetime"] = pd.to_datetime(
        df["Datetime"], errors="coerce"
    )

    df["PJME_MW"] = pd.to_numeric(
        df["PJME_MW"], errors="coerce"
    )

    df = df.dropna(subset=["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    # Temporal features
    df["Year"] = df["Datetime"].dt.year
    df["Month"] = df["Datetime"].dt.month
    df["Day"] = df["Datetime"].dt.day
    df["Hour"] = df["Datetime"].dt.hour
    df["DayOfWeek"] = df["Datetime"].dt.dayofweek
    df["DayOfYear"] = df["Datetime"].dt.dayofyear
    df["Quarter"] = df["Datetime"].dt.quarter

    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # Cyclical features
    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)

    # Historical features using exact timestamps
    for hours in [1, 24, 168]:

        history = df[["Datetime", "PJME_MW"]].copy()

        history["Datetime"] += pd.Timedelta(hours=hours)

        history = history.rename(
            columns={"PJME_MW": f"Lag_{hours}"}
        )

        history = history.groupby(
            "Datetime", as_index=False
        ).mean()

        df = df.merge(history, on="Datetime", how="left")

    # Remove incomplete observations
    df = df.dropna()

    # Remove original timestamp
    df = df.drop(columns=["Datetime"])

    return df.reset_index(drop=True),
