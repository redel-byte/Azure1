import pandas as pd


def azureml_main(dataframe1=None, dataframe2=None):
    if dataframe1 is None or dataframe2 is None or dataframe1.empty or dataframe2.empty:
        raise ValueError("Both Split Data outputs must be nonempty.")

    train = pd.to_datetime(dataframe1["Datetime"], errors="raise")
    test = pd.to_datetime(dataframe2["Datetime"], errors="raise")
    if train.isna().any() or test.isna().any():
        raise ValueError("A split contains a missing timestamp.")
    if not train.is_monotonic_increasing or not test.is_monotonic_increasing:
        raise ValueError("Both splits must be sorted by Datetime.")
    if train.max() >= test.min():
        raise ValueError("Training and test timestamps overlap.")

    total = len(train) + len(test)
    if abs(len(train) - total * 0.8) >= 1:
        raise ValueError("The split must allocate 80% of the rows to training.")

    return pd.DataFrame([{
        "train_rows": len(train),
        "test_rows": len(test),
        "train_fraction": len(train) / total,
        "last_train_timestamp": train.max().isoformat(),
        "first_test_timestamp": test.min().isoformat(),
    }]),
