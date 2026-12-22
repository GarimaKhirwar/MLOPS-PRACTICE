# training pipeline 


from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

# MLflow configuration
mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)
mlflow.set_experiment("Bike_Sharing_Demand_Prediction")


def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["cnt"])
    y_train = train_df["cnt"]

    X_test = test_df.drop(columns=["cnt"])
    y_test = test_df["cnt"]

    return X_train, X_test, y_train, y_test


def train_model():
    X_train, X_test, y_train, y_test = load_data()

    params = {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(run_name="random_forest_baseline"):

        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = {
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": mean_squared_error(y_test, predictions) ** 0.5,
            "r2": r2_score(y_test, predictions),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            input_example=X_train.head(5),
            serialization_format="pickle",
        )

        print("Training completed.")
        print("Parameters:", params)
        print("Metrics:", metrics)


if __name__ == "__main__":
    train_model()
