import asyncio
import json
from io import StringIO
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src import client as web
from src.api import app
from src.predict import pipeline
from src.preprocessing import add_features


project_root = Path(__file__).resolve().parents[1]


def request(method, path, **kwargs):
    """Send a request directly to FastAPI without starting a server."""
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
            return await api.request(method, path, **kwargs)

    return asyncio.run(send())


def post(path, **kwargs):
    return request("POST", path, **kwargs)


def test_root_opens_swagger():
    response = request("GET", "/", follow_redirects=True)
    assert response.history[0].status_code == 307
    assert response.url.path == "/docs"
    assert response.status_code == 200
    assert "Swagger UI" in response.text


@pytest.fixture
def customer():
    rows = pd.read_csv(project_root / "sample.csv")
    inputs = rows.drop(columns=["customerID", "Churn"], errors="ignore")
    return inputs.head(1).to_dict(orient="records")[0]


def test_preprocessing_handles_blank_total_for_new_customer(customer):
    customer["tenure"] = 0
    customer["TotalCharges"] = None

    result = add_features(pd.DataFrame([customer]))

    assert result.iloc[0]["TotalCharges"] == 0


def test_saved_pipeline_scores_customer(customer):
    scores = pipeline.predict_proba(pd.DataFrame([customer]))

    assert scores.shape == (1, 2)
    assert scores[0, 1] == pytest.approx(0.014749, abs=0.000001)


def test_valid_customer_returns_success(customer):
    response = post("/predict", json=customer)

    assert response.status_code == 200


def test_negative_tenure_is_rejected(customer):
    customer["tenure"] = -1

    response = post("/predict", json=customer)

    assert response.status_code == 422


def test_batch_response_matches_single_prediction(customer):
    single = post("/predict", json=customer)
    batch = post("/predict/batch", json=[customer])

    assert single.status_code == batch.status_code == 200
    assert set(single.json()) == {"churn_probability", "risk_level", "prediction"}
    assert batch.json() == [single.json()]


def test_export_preserves_ids_order_and_blank_total(monkeypatch):
    def local_score(path, payload):
        assert path == "/predict/batch"
        assert all("customerID" not in row for row in payload)
        assert payload[0]["TotalCharges"] is None
        return post(path, json=payload).json()

    monkeypatch.setattr(web, "score", local_score)
    rows = pd.read_csv(project_root / "sample.csv").iloc[::-1].copy()
    rows["customerID"] = ["0007", "NA"]
    rows.loc[rows.index[0], "TotalCharges"] = float("nan")
    scored = web.score_csv(StringIO(rows.to_csv(index=False)))
    assert scored.customerID.tolist() == ["0007", "NA"]
    assert scored.churn_probability.iloc[1] == pytest.approx(0.014749)


def test_invalid_csv_identifies_customer_row():
    rows = pd.read_csv(project_root / "sample.csv")
    rows.loc[1, "tenure"] = -1
    with pytest.raises(ValueError, match="Data row 2, tenure"):
        web.score_csv(StringIO(rows.to_csv(index=False)))


def test_overflow_charge_returns_validation_error(customer):
    customer["MonthlyCharges"] = float("inf")
    body = json.dumps(customer).replace("Infinity", "1e999")
    response = post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "MonthlyCharges"


@pytest.mark.parametrize("csv_text, message", [
    ("id,id\n1,2", "Duplicate"),
    ("id,tenure\n1,2,3", "Expected 2"),
    ("id,tenure\n1", "Expected 2"),
])
def test_ambiguous_csv_is_rejected(csv_text, message):
    with pytest.raises(ValueError, match=message):
        web.read_customers(StringIO(csv_text))
