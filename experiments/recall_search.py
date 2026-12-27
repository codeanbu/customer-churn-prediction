"""Run python -m experiments.recall_search from the repository root."""
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from experiments.compare_metrics import metrics, threshold_table
from experiments.retention_features import extended_pipeline
from src.predict import pipeline, settings

OUT = Path("reproduction/recall_search").resolve()
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def candidates():
    for features, base in [("original", pipeline), ("extended", extended_pipeline(pipeline))]:
        for weight in [1.0, 1.5, 2.0, pipeline.named_steps["model"].scale_pos_weight]:
            for depth, trees, penalty in [(2, 200, 10), (3, 140, 5), (4, 100, 12)]:
                model = clone(base)
                model.named_steps["model"].set_params(
                    n_estimators=trees, max_depth=depth, learning_rate=0.05,
                    reg_lambda=penalty, min_child_weight=5, subsample=0.85,
                    colsample_bytree=0.85, scale_pos_weight=weight, random_state=42
                )
                yield features, model
            model = clone(base)
            model.set_params(model=LogisticRegression(
                C=0.25, max_iter=1500, class_weight={0: 1, 1: weight}, random_state=42
            ))
            yield features, model


def choose_cutoff(scores, y, minimum):
    # Only consider thresholds detecting at least the required count, including ties.
    curve = threshold_table(scores, y)
    eligible = curve[(curve.recall * y.sum()).round() >= minimum]
    return float(eligible.loc[eligible.accuracy.idxmax(), "threshold"])


def assess(y, scores, cutoff, baseline):
    row = metrics(y, scores, cutoff)
    flagged = scores >= cutoff
    row.update(cutoff=cutoff, brier=brier_score_loss(y, scores), log_loss=log_loss(y, scores),
               lost=int((baseline & ~flagged).sum()),
               gained=int((~baseline & flagged & (y == 1)).sum()))
    return row


def check_tradeoffs(name, actual, scores, baseline):
    curve = threshold_table(scores, actual)
    feasible = curve[curve.accuracy >= .80]
    # The lowest score among previous true positives sets the strictest safe cutoff.
    preserve = float(scores[baseline].min())
    return dict(
        name=name,
        most_detected_at_80=round(feasible.recall.max() * actual.sum()) if len(feasible) else 0,
        originals_cutoff=preserve,
        originals_accuracy=float(((scores >= preserve) == actual).mean()),
    )


def main():
    data = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    train, rest = train_test_split(data, test_size=.30, stratify=data.Churn, random_state=42)
    val, _ = train_test_split(rest, test_size=.50, stratify=rest.Churn, random_state=42)
    X = train.drop(columns=["customerID", "Churn"])
    y = train.Churn.eq("Yes").astype(int)
    V = val[X.columns]
    actual = val.Churn.eq("Yes").astype(int).to_numpy()
    served = pipeline.predict_proba(V)[:, 1]
    cutoff = settings["decision_threshold"]
    baseline = (served >= cutoff) & (actual == 1)
    minimum = int(baseline.sum())
    assert len(actual) == 1056 and minimum == 221
    rows = [dict(name="served", **assess(actual, served, cutoff, baseline))]
    checks = [check_tradeoffs("served", actual, served, baseline)]

    OUT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (OUT / "mlflow.db").as_posix())
    experiment = "Recall constrained search"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(OUT / "runs").as_uri())
    mlflow.set_experiment(experiment)

    def record(name, fitted, parameters, cv_stats):
        scores = fitted.predict_proba(V)[:, 1]
        threshold = choose_cutoff(scores, actual, minimum)
        result = assess(actual, scores, threshold, baseline)
        assert result["detected"] >= minimum
        path = OUT / (name + ".joblib")
        joblib.dump(fitted, path)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(dict(parameters, folds=5, seed=42, minimum_detected=minimum))
            mlflow.log_metrics(cv_stats)
            mlflow.log_metrics({"val_" + k: v for k, v in result.items()})
            mlflow.log_artifact(str(path), "model")
            rows.append(dict(name=name, run_id=run.info.run_id, **cv_stats, **result))
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        checks.append(check_tradeoffs(name, actual, scores, baseline))
        pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
        print(name, result["detected"], result["false_alarms"], flush=True)

    # Training-only out-of-fold predictions measure ranking at high recall.
    for i, (features, model) in enumerate(candidates()):
        estimator = model.named_steps["model"]
        name = f"{i:02d}-{features}-{type(estimator).__name__}"
        oof = cross_val_predict(model, X, y, cv=FOLDS, method="predict_proba")[:, 1]
        threshold = choose_cutoff(oof, y, int(np.ceil(y.sum() * minimum / actual.sum())))
        cv = metrics(y, oof, threshold)
        record(name, model.fit(X, y), dict(estimator.get_params(), features=features),
               {"cv_ap": cv["ap"], "cv_accuracy": cv["accuracy"], "cv_f1": cv["f1"]})

    # Calibrate the training-fold winner and the original model without fitting on validation.
    winner = max(rows[1:], key=lambda row: (row["cv_accuracy"], row["cv_ap"]))
    best = joblib.load(OUT / (winner["name"] + ".joblib"))
    for label, model in [("served", pipeline), (winner["name"], best)]:
        for method in ["sigmoid", "isotonic"]:
            calibrated = CalibratedClassifierCV(clone(model), cv=FOLDS, method=method,
                                                ensemble=False, n_jobs=1)
            record(label + "-" + method, calibrated.fit(X, y),
                   {"source": label, "calibration": method}, {})


if __name__ == "__main__":
    main()
