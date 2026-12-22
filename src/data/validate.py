# data validation pipeline


from pathlib import Path
import pandas as pd


# Expected schema
EXPECTED_COLUMNS = {
    "instant": ("int64", "int32"),
    "dteday": ("object", "str", "string"),
    "season": ("int64", "int32"),
    "yr": ("int64", "int32"),
    "mnth": ("int64", "int32"),
    "hr": ("int64", "int32"),
    "holiday": ("int64", "int32"),
    "weekday": ("int64", "int32"),
    "workingday": ("int64", "int32"),
    "weathersit": ("int64", "int32"),
    "temp": ("float64", "float32"),
    "atemp": ("float64", "float32"),
    "hum": ("float64", "float32"),
    "windspeed": ("float64", "float32"),
    "casual": ("int64", "int32"),
    "registered": ("int64", "int32"),
    "cnt": ("int64", "int32")
}


# Valid value ranges
VALID_RANGES = {
    "season": (1, 4),
    "yr": (0, 1),
    "mnth": (1, 12),
    "hr": (0, 23),
    "holiday": (0, 1),
    "weekday": (0, 6),
    "workingday": (0, 1),
    "weathersit": (1, 4),
    "temp": (0, 1),
    "atemp": (0, 1),
    "hum": (0, 1),
    "windspeed": (0, 1),
    "casual": (0, float("inf")),
    "registered": (0, float("inf")),
    "cnt": (0, float("inf"))
}


def validate_data(df: pd.DataFrame) -> dict:

    report = {}

    # 1. Check required columns
    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
    report["missing_columns"] = list(missing_columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 2. Check unexpected columns
    unexpected_columns = set(df.columns) - set(EXPECTED_COLUMNS)
    report["unexpected_columns"] = list(unexpected_columns)

    # 3. Check data types
    dtype_errors = {}

    for column, expected_dtype in EXPECTED_COLUMNS.items():
        actual_dtype = str(df[column].dtype)

        if actual_dtype not in expected_dtype:
            dtype_errors[column] = {
                "expected": expected_dtype,
                "actual": actual_dtype
            }

    report["dtype_errors"] = dtype_errors

    # 4. Check missing values
    missing_values = df.isnull().sum()
    report["missing_values"] = {
        col: int(count)
        for col, count in missing_values.items()
        if count > 0
    }

    # 5. Check duplicate rows
    duplicate_count = int(df.duplicated().sum())
    report["duplicate_rows"] = duplicate_count

    # 6. Check valid ranges
    range_errors = {}

    for column, (minimum, maximum) in VALID_RANGES.items():

        invalid_mask = (
            (df[column] < minimum) |
            (df[column] > maximum)
        )

        invalid_count = int(invalid_mask.sum())

        if invalid_count > 0:
            range_errors[column] = invalid_count

    report["range_errors"] = range_errors

    # 7. Check target consistency
    target_errors = {}

    if "cnt" in df.columns:
        if not ((df["casual"] + df["registered"]) == df["cnt"]).all():
            target_errors["cnt_consistency"] = int(
                (
                    df["casual"] + df["registered"] != df["cnt"]
                ).sum()
            )

    report["target_errors"] = target_errors

    # 8. Determine validation status
    report["is_valid"] = not any([
        dtype_errors,
        report["missing_values"],
        duplicate_count,
        range_errors,
        target_errors
    ])

    return report


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[2]

    DATA_PATH = (
        ROOT / "data" / "raw" /
        "Bike-Sharing-Dataset" / "hour.csv"
    )

    df = pd.read_csv(DATA_PATH)

    validation_report = validate_data(df)

    print("\n========== VALIDATION REPORT ==========")

    for check, result in validation_report.items():
        print(f"{check}: {result}")

    if not validation_report["is_valid"]:
        raise ValueError("DATA VALIDATION FAILED!")

    print("\nDATA VALIDATION PASSED!")
