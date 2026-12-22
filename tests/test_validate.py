# validating tests 

import pandas as pd
import pytest

from src.data.validate import validate_data


@pytest.fixture
def valid_data():

    return pd.DataFrame({
        "instant": [1, 2, 3],
        "dteday": ["2011-01-01", "2011-01-02", "2011-01-03"],
        "season": [1, 1, 1],
        "yr": [0, 0, 0],
        "mnth": [1, 1, 1],
        "hr": [0, 1, 2],
        "holiday": [0, 0, 0],
        "weekday": [6, 0, 1],
        "workingday": [0, 0, 1],
        "weathersit": [1, 1, 1],
        "temp": [0.2, 0.3, 0.4],
        "atemp": [0.2, 0.3, 0.4],
        "hum": [0.5, 0.6, 0.7],
        "windspeed": [0.1, 0.2, 0.3],
        "casual": [5, 10, 15],
        "registered": [20, 30, 40],
        "cnt": [25, 40, 55]
    })


def test_valid_data_passes(valid_data):
    report = validate_data(valid_data)
    assert report["is_valid"] is True


def test_missing_column_detected(valid_data):
    invalid_data = valid_data.drop(columns=["season"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(invalid_data)


def test_incorrect_dtype_detected(valid_data):
    invalid_data = valid_data.copy()
    invalid_data["instant"] = invalid_data["instant"].astype("float64")

    report = validate_data(invalid_data)

    assert "instant" in report["dtype_errors"]


def test_missing_values_detected(valid_data):
    invalid_data = valid_data.copy()
    invalid_data.loc[0, "temp"] = None

    report = validate_data(invalid_data)

    assert report["missing_values"]["temp"] == 1
    assert report["is_valid"] is False


def test_duplicate_rows_detected(valid_data):
    invalid_data = pd.concat(
        [valid_data, valid_data.iloc[[0]]],
        ignore_index=True
    )

    report = validate_data(invalid_data)

    assert report["duplicate_rows"] == 1
    assert report["is_valid"] is False


def test_out_of_range_values_detected(valid_data):
    invalid_data = valid_data.copy()
    invalid_data.loc[0, "hr"] = 25

    report = validate_data(invalid_data)

    assert report["range_errors"]["hr"] == 1
    assert report["is_valid"] is False
