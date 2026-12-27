import json
from pathlib import Path

import joblib
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

pipeline = joblib.load(ARTIFACTS_DIR / "churn_pipeline.joblib")
settings = json.loads(
    (ARTIFACTS_DIR / "model_settings.json").read_text(encoding="utf-8")
)


def get_risk_level(score):
    if score >= settings["high_cutoff"]:
        return "High"
    if score >= settings["medium_cutoff"]:
        return "Medium"
    return "Low"


def predict_customers(customers):
    customer_data = pd.DataFrame(customers)
    scores = pipeline.predict_proba(customer_data)[:, 1]

    results = []
    for score in scores:
        score = float(score)
        prediction = "Yes" if score >= settings["decision_threshold"] else "No"

        results.append({
            "churn_probability": round(score, 6),
            "risk_level": get_risk_level(score),
            "prediction": prediction
        })

    return results