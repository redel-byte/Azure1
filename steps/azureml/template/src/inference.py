import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from workflow import FEATURES, TARGET, TIME, read_source


def prepare_features(history_path, request_path, output):
    requested = pd.read_csv(request_path, usecols=[TIME])
    requested[TIME] = pd.to_datetime(
        requested[TIME], format="%Y-%m-%d %H:%M:%S", errors="raise"
    )
    if requested.empty or requested[TIME].isna().any():
        raise ValueError("Provide at least one valid forecast timestamp.")

    # A batch may use only observations known before its earliest request.
    history = read_source(history_path).dropna(subset=[TIME, TARGET])
    history = history.loc[history[TIME] < requested[TIME].min()]
    history = history.drop_duplicates([TIME, TARGET], keep="first")
    observations = history.groupby(TIME)[TARGET].mean()

    time = requested[TIME].dt
    requested["Year"] = time.year
    requested["Month"] = time.month
    requested["Day"] = time.day
    requested["Hour"] = time.hour
    requested["DayOfWeek"] = time.dayofweek
    requested["DayOfYear"] = time.dayofyear
    requested["Quarter"] = time.quarter
    requested["IsWeekend"] = (time.dayofweek >= 5).astype(int)
    angle = 2 * np.pi * requested["Hour"] / 24
    requested["Hour_sin"] = np.sin(angle)
    requested["Hour_cos"] = np.cos(angle)

    for hours in (1, 24, 168):
        name = f"Lag_{hours}"
        requested[name] = (requested[TIME] - np.timedelta64(hours, "h")).map(observations)
        missing = requested[name].isna()
        if missing.any():
            first_missing = requested.loc[missing, TIME].iloc[0]
            raise ValueError(f"{name} is unavailable for {first_missing.isoformat()}.")

    output.mkdir(parents=True, exist_ok=True)
    requested[[TIME, *FEATURES]].to_csv(output / "features.csv", index=False)


def score(features, model_path, output):
    rows = pd.read_csv(features / "features.csv")
    model_file = model_path / "model.joblib" if model_path.is_dir() else model_path
    model = joblib.load(model_file)
    predictions = model.predict(rows[FEATURES])
    output.mkdir(parents=True, exist_ok=True)
    rows[[TIME]].assign(Predicted_MW=predictions).to_csv(
        output / "predictions.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description="Score timestamps without retraining")
    steps = parser.add_subparsers(dest="step", required=True)
    prepare_step = steps.add_parser("features")
    prepare_step.add_argument("--history", required=True, type=Path)
    prepare_step.add_argument("--request", required=True, type=Path)
    prepare_step.add_argument("--output", required=True, type=Path)
    score_step = steps.add_parser("score")
    score_step.add_argument("--features", required=True, type=Path)
    score_step.add_argument("--model", required=True, type=Path)
    score_step.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.step == "features":
        prepare_features(args.history, args.request, args.output)
    else:
        score(args.features, args.model, args.output)


if __name__ == "__main__":
    main()
