"""Optional account features for the retention experiment only."""
import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import add_features


def account_features(frame):
    data = add_features(frame)
    data["log_tenure"] = np.log1p(data.tenure)
    data["bill_gap"] = data.MonthlyCharges - data.average_monthly_spend
    data["support_count"] = data[["TechSupport", "OnlineSecurity"]].eq("Yes").sum(axis=1)
    data["streaming_count"] = data[["StreamingTV", "StreamingMovies"]].eq("Yes").sum(axis=1)
    data["monthly_plan_tenure"] = data.log_tenure * data.Contract.eq("Month-to-month")
    data["plan_service"] = data.Contract + " / " + data.InternetService
    return data


def extended_pipeline(original):
    model = clone(original)
    prep = model.named_steps["preprocessing"]
    prep.set_params(add_features=FunctionTransformer(account_features))
    encoder = prep.named_steps["encode_columns"]
    extra = {
        "numeric": ["log_tenure", "bill_gap", "support_count", "streaming_count",
                    "monthly_plan_tenure"],
        "categorical": ["plan_service"],
    }
    encoder.transformers = [
        (name, transform, list(columns) + extra[name])
        for name, transform, columns in encoder.transformers
    ]
    return model
