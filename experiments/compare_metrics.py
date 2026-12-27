"""Run from the project root with python -m experiments.compare_metrics.

Compare XGBoost settings using training folds and validation only.
All exports go to reproduction/optimization, separate from the app.
"""
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from pathlib import Path
import mlflow
import joblib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score
from src.predict import pipeline, settings


def threshold_table(scores, actual):
    # Each distinct score is a possible cutoff. Group ties before counting.
    rows = pd.DataFrame({'threshold':scores,'churn':np.asarray(actual)})
    groups = rows.groupby('threshold',sort=True).churn.agg(['sum','size']).iloc[::-1]
    tp = groups['sum'].cumsum()
    flagged = groups['size'].cumsum()
    total = actual.sum()
    return pd.DataFrame({'recall':tp/total, 'f1':2*tp/(total+flagged),
                         'accuracy':1-(flagged+total-2*tp)/len(actual)}).reset_index()


def metrics(actual, scores, cutoff):
    pred = scores >= cutoff
    _, fp, fn, tp = confusion_matrix(actual,pred).ravel()
    return dict(accuracy=accuracy_score(actual,pred),precision=precision_score(actual,pred),
                recall=recall_score(actual,pred),f1=f1_score(actual,pred),
                ap=average_precision_score(actual,scores),roc_auc=roc_auc_score(actual,scores),
                detected=int(tp),false_alarms=int(fp),missed=int(fn))


def main():
    df = pd.read_csv('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    train, rest = train_test_split(df, test_size=.3, random_state=42, stratify=df.Churn)
    val, _ = train_test_split(rest, test_size=.5, random_state=42, stratify=rest.Churn)
    X = train.drop(columns=['customerID','Churn'])
    y = train.Churn.eq('Yes').astype(int)
    validation = val[X.columns]
    target = val.Churn.eq('Yes').astype(int)

    out = Path('reproduction/optimization').resolve()
    out.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri('sqlite:///' + (out/'mlflow.db').as_posix())
    name = 'Churn validation experiments'
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(out/'runs').as_uri())
    mlflow.set_experiment(name)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Use training folds to select the candidate before checking validation.
    trials = [{}]
    for depth in [2, 3, 4]:
        for weight in [1.5, pipeline.named_steps['model'].scale_pos_weight]:
            for penalty in [2, 10]:
                trials.append(dict(max_depth=depth, scale_pos_weight=weight, reg_lambda=penalty,
                                   min_child_weight=5, subsample=.85, colsample_bytree=.85,
                                   n_estimators=200, learning_rate=.05))

    runs = []
    for i,params in enumerate(trials):
        candidate = clone(pipeline)
        candidate.named_steps['model'].set_params(**params)
        with mlflow.start_run(run_name=f'XGB-{i:02d}') as run:
            oof = cross_val_predict(candidate, X, y, cv=folds, method='predict_proba')[:,1]
            curve = threshold_table(oof,y)
            if i == 0:
                min_f1 = metrics(y, oof, settings['decision_threshold'])['f1']
            eligible = curve[(curve.recall >= .70) & (curve.f1 >= min_f1)]
            if eligible.empty:
                eligible = curve[curve.recall >= .70]
            cutoff = float(eligible.loc[eligible.accuracy.idxmax(),'threshold'])
            stats = metrics(y,oof,cutoff)
            candidate.fit(X,y)
            path = out/f'XGB-{i:02d}.joblib'
            joblib.dump(candidate,path)
            mlflow.log_params(candidate.named_steps['model'].get_params())
            mlflow.log_params(dict(folds=5, seed=42, cutoff=cutoff))
            mlflow.log_metrics({'oof_'+key:value for key,value in stats.items()})
            mlflow.log_artifact(str(path),'model')
            runs.append(dict(trial=i,run_id=run.info.run_id,threshold=cutoff,**stats))
    comparison = pd.DataFrame(runs)
    comparison.to_csv(out/'cv_results.csv',index=False)
    winner = comparison.sort_values('ap',ascending=False).iloc[0]
    print(comparison.drop(columns='run_id').round(4).to_string(index=False))
    print('Winner by out-of-fold AP',winner.trial)
    candidate = joblib.load(out/f"XGB-{int(winner.trial):02d}.joblib")
    candidate_scores = candidate.predict_proba(validation)[:,1]
    def evaluate(label,scores,cutoff):
        return dict(strategy=label,cutoff=cutoff,**metrics(target,scores,cutoff))

    baseline_scores = pipeline.predict_proba(validation)[:,1]
    results = [evaluate('Served',baseline_scores,settings['decision_threshold']),
               evaluate('CV selection',candidate_scores,winner.threshold)]
    for label,values in [('Original',baseline_scores),('CV winner',candidate_scores)]:
        curve = threshold_table(values,target)
        for goal in ['f1','balanced','accuracy']:
            pool = curve[curve.recall >= .70] if goal=='balanced' else curve
            best = pool.loc[pool['f1' if goal=='f1' else 'accuracy'].idxmax()]
            results.append(evaluate(label+' / '+goal,values,best.threshold))
    summary = pd.DataFrame(results)
    print(summary.round(5).to_string(index=False))
    summary.to_csv(out/'validation.csv',index=False)


if __name__ == "__main__":
    main()
