"""CSV handling and the HTTP client shared by both screens."""
import csv
import io
import os

import pandas as pd
import requests
from pydantic import ValidationError

from src.schemas import Customer

API = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000").rstrip("/")


def validate(row, prefix=""):
    try:
        return Customer.model_validate(row).model_dump()
    except ValidationError as exc:
        error = exc.errors()[0]
        raise ValueError(f"{prefix}{error['loc'][0]} — {error['msg']}") from exc


def score(path, data):
    try:
        response = requests.post(API + path, json=data, timeout=60)
        if response.status_code == 422:
            raise ValueError("API rejected the inputs. Check the sample CSV and field types.")
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise ValueError("Prediction API unavailable. Check the service and CHURN_API_URL, then retry.") from exc


def read_customers(file):
    """Reject ambiguous columns and malformed rows before assigning scores."""
    text = file.read()
    try:
        if isinstance(text, bytes):
            text = text.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = [field.strip() for field in next(reader, [])]
        if not headers or not all(headers):
            raise ValueError("Use the example CSV with a name for every column.")
        if len(set(headers)) != len(headers):
            raise ValueError("Duplicate CSV column names. Keep one copy of each column.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"Data row {len(rows) + 1} has {len(row)} fields. "
                                 f"Expected {len(headers)}.")
            rows.append(row)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Use a UTF-8 CSV with correctly quoted fields.") from exc
    frame = pd.DataFrame(rows, columns=headers, dtype=str)
    missing = [name for name, field in Customer.model_fields.items()
               if field.is_required() and name not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("The CSV needs at least one customer.")
    return frame


def customer_from_csv(row, index):
    """Convert CSV text to the same input types used by the customer form."""
    if row["SeniorCitizen"] in ("0", "1"):
        row["SeniorCitizen"] = int(row["SeniorCitizen"])
    if not row.get("TotalCharges", "").strip():
        row["TotalCharges"] = None
    return validate(row, f"Data row {index}, ")


def score_csv(file):
    frame = read_customers(file)
    records = []
    for index, row in enumerate(frame.to_dict("records"), start=1):
        records.append(customer_from_csv(row, index))

    results = score("/predict/batch", records)
    if not isinstance(results, list) or len(results) != len(frame):
        raise ValueError("Incomplete API result. Retry the batch.")
    for field in ("churn_probability", "risk_level", "prediction"):
        if any(not isinstance(item, dict) or field not in item for item in results):
            raise ValueError("Unexpected API result. Check the prediction service.")
        frame[field] = [item[field] for item in results]
    return frame
