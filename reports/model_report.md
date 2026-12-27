# Model report | Telecom customer churn

## Selection

The IBM sample contains 7,043 accounts, of which 1,869 churned (26.54%). The stratified split with seed 42 gave 4,930 training, 1,056 validation and 1,057 test accounts. The pipeline excludes customerID and Churn. It sets 11 blank totals to zero for new accounts, derives tenure group, add-on count and average spend, imputes numeric medians, standardizes numeric values and one-hot encodes categories.

We weighted the churn class and searched four configurations per family with five stratified folds. Average precision (AP) summarizes precision across recall levels and emphasizes retrieval of the minority class. We used validation AP to choose the model.

| Model | Version | CV AP for tuned model | Validation AP | Validation ROC-AUC |
|---|---|---:|---:|---:|
| Logistic regression | Initial | — | .6357 | .8464 |
| Logistic regression | Tuned | .6616 | .6357 | .8464 |
| Random forest | Initial | — | .5923 | .8200 |
| Random forest | Tuned | .6591 | .6139 | .8382 |
| XGBoost | Initial | — | .6080 | .8235 |
| **XGBoost** | **Tuned** | **.6654** | **.6438** | **.8478** |

The [six verified MLflow runs](mlflow_runs.csv) include model parameters, run IDs, validation scores and pipeline hashes. The [MLflow screenshot](mlflow_runs.png) shows this independent reproduction. The tuned XGBoost run `c80556e35f0347368b65d4c7c6bb4db1` produced a byte-identical copy of the served pipeline. The same six validation results appear in the original combined notebook. Class weights penalize missed churners without inventing service combinations. Each training fold fits its own preprocessing.

## Decision and held-out results

Validation F1 peaked at .6443 with precision .5443 and recall .7893. F1 gives equal emphasis to precision and recall when campaign costs are unknown. Scores below .5606227517127991 return Low and No. Medium starts there, and High starts at .7803113758563995, halfway to 1. Both return Yes. The high band is a prioritization heuristic. The API compares unrounded scores before displaying six decimals.

| Model | Cutoff | Accuracy | ROC-AUC | PR-AUC | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression, initial | .5802 | .7824 | .8422 | .6535 | .6545 | .5731 | .7117 | .6349 |
| Random forest, tuned | .4884 | .7701 | .8403 | .6731 | .6738 | .5490 | .7580 | .6368 |
| **XGBoost, tuned** | **.5606** | **.7739** | **.8341** | **.6548** | **.6558** | **.5577** | **.7224** | **.6295** |

Accuracy counts correct decisions across all accounts. Predicting that everyone stays would already be correct for 776 of 1,057 accounts (73.42%) while missing every churner. ROC-AUC measures how well scores rank churners above customers who stay. PR-AUC uses trapezoids under the precision–recall curve. AP weights precision by each increase in recall, so the two areas differ slightly.

At the selected threshold, 55.77% of flagged accounts churned (precision) and the model detected 72.24% of actual churners (recall). Lowering the threshold expands the call list and can increase false alarms. Raising it reduces outreach and can miss more churners. Each family used its own validation F1 cutoff before the final comparison.

Random forest led on test AP. Switching now would use the test set for selection. The locally served XGBoost found 203 of 281 churners and flagged 161 customers who stayed. It missed 78 churners and correctly cleared 615 accounts.

![Confusion matrix, ROC and precision-recall curves](evaluation.png)

## Why the original model remains in the app

After final evaluation, we used the training and validation partitions to explore whether accuracy could reach 80% while still detecting at least 221 of the 280 validation churners. The following figures come from the same 1,056 validation accounts. They are separate from the held-out results above.

| Validation measure | Current XGBoost | Candidate 18 |
|---|---:|---:|
| Accuracy | 76.89% | 77.75% |
| Precision | 54.43% | 55.61% |
| Recall | 78.93% | 79.64% |
| F1 | 64.43% | 65.49% |
| Churners detected | 221 | 223 |
| False alarms | 185 | 178 |

Recall tells the team how many customers who would leave appear on the call list. Precision tells them how many calls reach actual churners. F1 balances these two measures. Across the original model and 36 additional configurations, the highest detection count at 80% accuracy or better was 178. That would leave at least 43 more churners off the list than the current decision rule.

Candidate 18 made nine more correct decisions. It found ten previously missed churners but missed eight previously detected ones. We selected its threshold on the same validation data and compared many alternatives. The small gain needs confirmation on fresh accounts before changing the model. We kept the original validation-selected XGBoost and its saved thresholds. See the [optimization study](optimization.md) for calibration results and run-level evidence.

## What the model relies on

![Ten most influential inputs by validation AP drop](drivers.png)

Shuffling tenure reduced validation AP by .1279 on average across five repeats. Contract followed at .0995. The remaining drivers were TotalCharges (.0347), InternetService (.0252), MonthlyCharges (.0178), TechSupport (.0137), PaperlessBilling (.0111), OnlineSecurity (.0091), SeniorCitizen (.0017) and OnlineBackup (.0004). Shuffling raw inputs also changes their derived features. Correlated features may share importance. These rankings cannot explain why one customer leaves.

Before operational use, measure calibration on newer accounts, check errors across demographic groups and compare campaign costs with incremental retention in a randomized trial. Class weighting can distort probability estimates. The random split does not test future performance.
