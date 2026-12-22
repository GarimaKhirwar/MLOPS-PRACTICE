
from pathlib import Path
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[2]

client = MlflowClient(
    tracking_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

MODEL_NAME = "Bike_Sharing_RandomForest"
MODEL_VERSION = "1"


def promote_model():
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=MODEL_VERSION,
    )

    model = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias="champion",
    )

    print("Model promoted successfully.")
    print("Model:", model.name)
    print("Version:", model.version)
    print("Alias:", "champion")


if __name__ == "__main__":
    promote_model()
