import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def add_features(customers):
    customers = customers.copy()

    # Apply the same TotalCharges cleaning rule to raw API inputs.
    customers["TotalCharges"] = pd.to_numeric(
        customers["TotalCharges"], errors="coerce"
    )
    new_customer = customers["tenure"] == 0
    missing_charges = customers["TotalCharges"].isna()
    customers.loc[new_customer & missing_charges, "TotalCharges"] = 0

    # 1. Group customers by how long they have stayed.
    customers["tenure_group"] = pd.cut(
        customers["tenure"],
        bins=[0, 12, 24, 48, float("inf")],
        labels=["0-12", "13-24", "25-48", "49+"],
        include_lowest=True
    )

    # 2. Count the add-ons the customer has subscribed to.
    add_on_columns = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    customers["add_on_count"] = customers[add_on_columns].eq("Yes").sum(axis=1)

    # 3. Estimate average monthly spend from accumulated charges.
    months = customers["tenure"].where(~new_customer)
    customers["average_monthly_spend"] = customers["TotalCharges"] / months
    customers.loc[new_customer, "average_monthly_spend"] = (
        customers.loc[new_customer, "MonthlyCharges"]
    )

    return customers


def build_preprocessor(input_columns):
    numeric_columns = [
        "tenure", "MonthlyCharges", "TotalCharges",
        "add_on_count", "average_monthly_spend"
    ]
    categorical_columns = [
        column for column in input_columns if column not in numeric_columns
    ]
    categorical_columns.append("tenure_group")

    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    encode_columns = ColumnTransformer([
        ("numeric", numeric_steps, numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ])

    return Pipeline([
        ("add_features", FunctionTransformer(add_features, validate=False)),
        ("encode_columns", encode_columns)
    ])