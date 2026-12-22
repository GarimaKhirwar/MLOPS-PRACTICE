
from pathlib import Path
import pandas as pd


def preprocess_data(df: pd.DataFrame, train_ratio: float = 0.8):

    # 1. Validate input
    if df.empty:
        raise ValueError("Input dataset is empty.")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    required_columns = {
        "instant", "dteday", "hr", "casual", "registered", "cnt"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    # 2. Convert date column
    df["dteday"] = pd.to_datetime(
        df["dteday"],
        errors="raise"
    )

    # 3. Sort chronologically
    df = df.sort_values("instant").reset_index(drop=True)

    # 4. Feature engineering
    df["day"] = df["dteday"].dt.day
    df["dayofyear"] = df["dteday"].dt.day_of_year

    # 5. Remove leakage and irrelevant columns
    df = df.drop(
        columns=[
            "instant",
            "dteday",
            "casual",
            "registered"
        ]
    )

    # 6. Separate features and target
    X = df.drop(columns=["cnt"])
    y = df["cnt"]

    # 7. Chronological train-test split
    split_index = int(len(df) * train_ratio)

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    return X_train, X_test, y_train, y_test


def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test
):

    root = Path(__file__).resolve().parents[2]

    output_dir = root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data = X_train.copy()
    train_data["cnt"] = y_train

    test_data = X_test.copy()
    test_data["cnt"] = y_test

    train_data.to_csv(
        output_dir / "train.csv",
        index=False
    )

    test_data.to_csv(
        output_dir / "test.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully.")
    print(f"Training data: {train_data.shape}")
    print(f"Testing data: {test_data.shape}")


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[2]

    DATA_PATH = (
        ROOT / "data" / "raw" /
        "Bike-Sharing-Dataset" / "hour.csv"
    )

    df = pd.read_csv(DATA_PATH)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n========== PREPROCESSING SUMMARY ==========")
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)
    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)
    print("\nFeatures:", X_train.columns.tolist())
