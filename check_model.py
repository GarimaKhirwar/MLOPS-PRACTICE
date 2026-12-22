from pathlib import Path
import mlflow

from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent

tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()

model = client.get_model_version_by_alias(
    name="Bike_Sharing_RandomForest",
    alias="champion"
)

run = client.get_run(model.run_id)

experiment = client.get_experiment(
    run.info.experiment_id
)

print("Model name:", model.name)
print("Model version:", model.version)
print("Model source:", model.source)
print("Artifact location:", experiment.artifact_location)