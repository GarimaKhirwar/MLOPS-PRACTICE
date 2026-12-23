
from pathlib import Path
from src.monitoring.prediction_logger import log_prediction

import mlflow.pyfunc
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import os

ROOT = Path(__file__).resolve().parents[2]

# Connect to MLflow tracking database
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)

# Load portable model
MODEL_URI = os.getenv(
    "MODEL_URI",
    str(ROOT / "models" / "portable_model")
)

model = mlflow.pyfunc.load_model(MODEL_URI)



app = FastAPI(
    title="Bike Sharing Demand Prediction API",
    description="Predict hourly bike rental demand using a registered MLflow model.",
    version="1.0.0",
)


class PredictionInput(BaseModel):
    season: int = Field(ge=1, le=4)
    yr: int = Field(ge=0, le=1)
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1)
    atemp: float = Field(ge=0, le=1)
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)
    day: int = Field(ge=1, le=31)
    dayofyear: int = Field(ge=1, le=366)


@app.get("/")
def home():
    return {
        "message": "Bike Sharing Prediction API is running",
        "model": MODEL_URI,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_URI,
    }


@app.post("/predict")
def predict(data: PredictionInput):
    try:
        input_df = pd.DataFrame([data.model_dump()])

        prediction = model.predict(input_df)

        log_prediction(
            input_data=data.model_dump(),
            prediction=prediction
        )

        return {
            "predicted_bike_rentals": max(0, round(float(prediction[0]))),
            "model": MODEL_URI,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
