import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET = "PJME_MW"
TIME = "Datetime"
FEATURES = [
    "Year", "Month", "Day", "Hour", "DayOfWeek", "DayOfYear", "Quarter",
    "IsWeekend", "Hour_sin", "Hour_cos", "Lag_1", "Lag_24", "Lag_168",
]


def read_source(path):
    data = pd.read_csv(path, usecols=[TIME, TARGET])
    data[TIME] = pd.to_datetime(data[TIME], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(path, output):
    data = read_source(path)
    data.describe(include="all").to_csv(output / "summary.csv")
    write_json(output / "quality.json", {
        "rows": len(data),
        "missing_or_invalid": data.isna().sum().to_dict(),
        "exact_duplicate_rows": int(data.duplicated().sum()),
    })


def prepare(path, output):
    data = read_source(path).dropna(subset=[TIME, TARGET])
    data = data.drop_duplicates(subset=[TIME, TARGET], keep="first")
    data = data.sort_values(TIME, kind="stable").reset_index(drop=True)
    time = data[TIME].dt
    data["Year"] = time.year
    data["Month"] = time.month
    data["Day"] = time.day
    data["Hour"] = time.hour
    data["DayOfWeek"] = time.dayofweek
    data["DayOfYear"] = time.dayofyear
    data["Quarter"] = time.quarter
    data["IsWeekend"] = (time.dayofweek >= 5).astype(int)
    angle = 2 * np.pi * data["Hour"] / 24
    data["Hour_sin"] = np.sin(angle)
    data["Hour_cos"] = np.cos(angle)

    historical = data.groupby(TIME)[TARGET].mean()
    for hours in (1, 24, 168):
        previous = data[TIME] - np.timedelta64(hours, "h")
        data[f"Lag_{hours}"] = previous.map(historical)

    data = data[[TIME, TARGET, *FEATURES]].dropna().reset_index(drop=True)
    split_at = int(len(data) * 0.8)
    if not 0 < split_at < len(data):
        raise ValueError("Not enough rows with all three lag values for an 80/20 split.")
    # Keep every observation at the boundary timestamp on the same side.
    first_test_time = data.iloc[split_at][TIME]
    train = data.loc[data[TIME] < first_test_time]
    test = data.loc[data[TIME] >= first_test_time]
    if train.empty or len(test) < 2:
        raise ValueError("The chronological split needs training rows and at least two test rows.")

    train.to_csv(output / "train.csv", index=False)
    test.to_csv(output / "test.csv", index=False)
    write_json(output / "split.json", {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_fraction": len(train) / len(data),
        "last_train_timestamp": train[TIME].max().isoformat(),
        "first_test_timestamp": test[TIME].min().isoformat(),
    })


def train(split, output):
    data = pd.read_csv(split / "train.csv")
    model = Ridge(alpha=0.001, fit_intercept=True)
    model.fit(data[FEATURES], data[TARGET])
    joblib.dump(model, output / "model.joblib")


def score(split, model, output):
    data = pd.read_csv(split / "test.csv")
    predictions = joblib.load(model / "model.joblib").predict(data[FEATURES])
    actual = data[TARGET]
    data[[TIME, TARGET]].assign(Predicted_MW=predictions).to_csv(
        output / "predictions.csv", index=False
    )
    write_json(output / "metrics.json", {
        "mae_mw": mean_absolute_error(actual, predictions),
        "rmse_mw": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": r2_score(actual, predictions),
        "test_rows": len(data),
    })


def main():
    parser = argparse.ArgumentParser(description="Electricity forecasting pipeline steps")
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("summarize", "prepare", "train", "score"):
        step = steps.add_parser(name)
        step.add_argument("--output", required=True, type=Path)
        if name in ("summarize", "prepare"):
            step.add_argument("--raw-csv", required=True, type=Path)
        else:
            step.add_argument("--split", required=True, type=Path)
        if name == "score":
            step.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.step == "summarize":
        summarize(args.raw_csv, args.output)
    elif args.step == "prepare":
        prepare(args.raw_csv, args.output)
    elif args.step == "train":
        train(args.split, args.output)
    else:
        score(args.split, args.model, args.output)


if __name__ == "__main__":
    main()
