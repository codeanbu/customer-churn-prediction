import json
import logging
from datetime import datetime, timezone
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field

from src.predict import predict_customers
from src.schemas import Customer

app = FastAPI(title="Customer Churn Prediction API")
logger = logging.getLogger("uvicorn.error")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Raw rejected values can contain NaN or Infinity, which JSON cannot encode.
    details = [
        {key: error[key] for key in ("loc", "msg", "type")}
        for error in exc.errors()
    ]
    logger.info("Rejected request %s", json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "path": request.url.path,
        "status": 422,
        "fields": [error["loc"] for error in details],
    }))
    return JSONResponse(status_code=422, content={"detail": details})


def score_and_log(customers):
    start = perf_counter()
    inputs = [customer.model_dump() for customer in customers]
    results = predict_customers(inputs)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "results": results,
        "response_time_ms": round((perf_counter() - start) * 1000, 2)
    }
    logger.info("Prediction request %s", json.dumps(log_entry))
    return results


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def open_docs():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    return score_and_log([customer])[0]


@app.post("/predict/batch")
def predict_batch(customers: Annotated[list[Customer], Field(min_length=1)]):
    return score_and_log(customers)
