
from pathlib import Path

import mlflow
from mlflow import MlflowClient


ROOT = Path(__file__).resolve().parents[2]

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

client = MlflowClient()

EXPERIMENT_NAME = "Bike_Sharing_Demand_Prediction"
MODEL_NAME = "Bike_Sharing_RandomForest"


def register_best_model():

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError("MLflow experiment not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
    )

    successful_runs = [
        run for run in runs
        if run.info.status == "FINISHED"
        and "rmse" in run.data.metrics
    ]

    if not successful_runs:
        raise RuntimeError("No successful training runs found.")

    # Select the run with the lowest RMSE
    best_run = min(
        successful_runs,
        key=lambda run: run.data.metrics["rmse"]
    )

    report_path = ROOT / "reports" / "evaluation_report.json"

    import json

    with open(report_path) as file:
        report = json.load(file)

    if report["run_id"] != best_run.info.run_id:
        raise RuntimeError(
            "Evaluation report does not belong to the best run. "
            "Evaluate the selected run before registration."
        )

    if not report["passed"]:
        raise RuntimeError("Model failed evaluation. Registration blocked.")

    model_uri = (
        f"runs:/{best_run.info.run_id}/random_forest_model"
    )

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    print("Model registered successfully.")
    print("Model name:", MODEL_NAME)
    print("Model version:", registered_model.version)
    print("Source run:", best_run.info.run_id)


if __name__ == "__main__":
    register_best_model()
