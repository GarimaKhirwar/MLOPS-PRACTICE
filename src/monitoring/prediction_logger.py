
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = ROOT / "logs"
LOG_PATH = LOG_DIR / "predictions.csv"


def log_prediction(input_data: dict, prediction: float):

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **input_data,
        "prediction": prediction
    }

    log_df = pd.DataFrame([record])

    log_df.to_csv(
        LOG_PATH,
        mode="a",
        header=not LOG_PATH.exists(),
        index=False
    )

    print(f"Prediction logged: {prediction}")
