
from fastapi.testclient import TestClient

from src.deployment.app import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    payload = {
        "season": 2,
        "yr": 1,
        "mnth": 6,
        "hr": 17,
        "holiday": 0,
        "weekday": 2,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.7,
        "atemp": 0.65,
        "hum": 0.5,
        "windspeed": 0.2,
        "day": 15,
        "dayofyear": 166
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_bike_rentals" in result
    assert isinstance(result["predicted_bike_rentals"], int)
    assert result["predicted_bike_rentals"] >= 0


def test_prediction_rejects_invalid_input():
    payload = {
        "season": 10,
        "yr": 1,
        "mnth": 6,
        "hr": 17,
        "holiday": 0,
        "weekday": 2,
        "workingday": 1,
        "weathersit": 1,
        "temp": 0.7,
        "atemp": 0.65,
        "hum": 0.5,
        "windspeed": 0.2,
        "day": 15,
        "dayofyear": 166
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
