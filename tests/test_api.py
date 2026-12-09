
import pytest
from fastapi.testclient import TestClient
from joblib import hash as joblib_hash

from api.main import create_app
from api.model_service import ModelService


@pytest.fixture(scope="module")
def client():
    app = create_app(ModelService())

    with TestClient(app) as test_client:
        yield test_client


VALID_PAYLOAD = {
    "age": 45,
    "campaign": 1,
    "previous": 0,
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191.0,
    "pdays": None,
    "job": "management",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "aug",
    "day_of_week": "thu",
    "poutcome": "nonexistent",
    "previously_contacted": 0,
}


def test_health_returns_loaded_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == "1.0.0"


def test_predict_returns_valid_response(client):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200

    result = response.json()

    assert set(result.keys()) == {
        "prediction",
        "probability",
        "threshold",
        "model_version",
    }
    assert result["prediction"] in (0, 1)
    assert 0 <= result["probability"] <= 1
    assert result["threshold"] == 0.55
    assert result["model_version"] == "1.0.0"


def test_predict_does_not_change_model_state(client):
    model_service = client.app.state.model_service
    model_hash_before = joblib_hash(model_service.model)

    first_response = client.post("/predict", json=VALID_PAYLOAD)
    second_response = client.post("/predict", json=VALID_PAYLOAD)

    model_hash_after = joblib_hash(model_service.model)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert model_hash_before == model_hash_after


def test_predict_rejects_missing_fields(client):
    response = client.post("/predict", json={"age": 45})

    assert response.status_code == 422


def test_predict_rejects_extra_duration_field(client):
    payload = VALID_PAYLOAD.copy()
    payload["duration"] = 100

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_binary_feature(client):
    payload = VALID_PAYLOAD.copy()
    payload["previously_contacted"] = 2

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
