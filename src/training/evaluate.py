
from pathlib import Path
import json

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
REPORT_PATH = ROOT / "reports" / "evaluation_report.json"

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("Bike_Sharing_Demand_Prediction")


def evaluate_model():

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df.drop(columns=["cnt"])
    y_test = test_df["cnt"]

    # Load the latest successfully completed training run
    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=["1"],
        order_by=["start_time DESC"],
    )

    successful_runs = [
        run for run in runs
        if run.info.status == "FINISHED"
        and run.data.metrics.get("rmse") is not None
    ]

    if not successful_runs:
        raise RuntimeError("No successful training runs found.")

    latest_run = successful_runs[0]

    model_uri = f"runs:/{latest_run.info.run_id}/random_forest_model"

    model = mlflow.sklearn.load_model(model_uri)

    predictions = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }

    # Initial acceptance thresholds — we'll tune them using results
    thresholds = {
        "max_rmse": 100,
        "max_mae": 70,
        "min_r2": 0.70,
    }

    passed = (
        metrics["rmse"] <= thresholds["max_rmse"]
        and metrics["mae"] <= thresholds["max_mae"]
        and metrics["r2"] >= thresholds["min_r2"]
    )

    report = {
        "run_id": latest_run.info.run_id,
        "metrics": metrics,
        "thresholds": thresholds,
        "passed": passed,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w") as file:
        json.dump(report, file, indent=4)

    print("\nEvaluation Results")
    print("------------------")
    print("Metrics:", metrics)
    print("Thresholds:", thresholds)
    print("Model approved:", passed)


if __name__ == "__main__":
    evaluate_model()
