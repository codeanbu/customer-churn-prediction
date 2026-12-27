# Recall-constrained optimization

The [validation comparison](optimization_results.csv) includes the current model and 36 MLflow runs. The [threshold checks](optimization_checks.csv) show the most churners each model could detect at 80% accuracy or higher and the accuracy attainable while retaining every previously detected churner. A zero in the first column of counts indicates that the model never reached 80% accuracy.

The earlier [13-run screening study](../experiments/compare_metrics.py) explored regularization and class weights with a lower recall target. Its [training-fold results](screening_cv.csv) and [validation results](screening_validation.csv) are separate from this stricter comparison. Run it with `python -m experiments.compare_metrics` after installing the training dependencies.

Exploratory validation study only. The original model, app thresholds and test report remain unchanged. Run `.venv\Scripts\python.exe -m experiments.recall_search` from the repository root with both sets of dependencies installed. This writes candidate models, results.csv, checks.csv and MLflow records under reproduction/recall_search/.

The original split has 4,930 training and 1,056 validation accounts. We recreated it with seed 42 and left test predictions out. We used stratified five-fold training predictions to assess 24 XGBoost and eight logistic regression candidates. We tried the original features and six additional account features, including log tenure, current charge minus historical monthly average, support and streaming counts, tenure on a monthly plan and contract by internet service. Weight ratios ranged from 1 to the training class ratio. We varied tree depth, tree count and regularization. Four additional runs tested sigmoid and isotonic calibration on the original model and the training-fold leader.

For each model we searched score cutoffs for the highest validation accuracy subject to detecting at least 221 of the 280 churners. The comparison below uses the same validation accounts throughout.

| Measure | Current | Candidate 18 |
|---|---:|---:|
| Accuracy | 76.89% | 77.75% |
| Precision | 54.43% | 55.61% |
| Recall | 78.93% | 79.64% |
| F1 | 64.43% | 65.49% |
| Average precision | 0.6438 | 0.6466 |
| ROC-AUC | 0.8478 | 0.8518 |
| Brier score (lower is better) | 0.1638 | 0.1332 |
| Detected / missed | 221 / 59 | 223 / 57 |
| False alarms | 185 | 178 |

Candidate 18 used extended features, 100 trees of depth 4, learning rate 0.05, L2 penalty 12 and equal class weights. Its cutoff was 0.3143155873. The original score scale differs because it uses positive class weighting. The candidate identified ten new churners but lost eight previous detections. Sigmoid calibration improved the original Brier score to 0.1351 while preserving its classifications after threshold adjustment.

No tested configuration achieved 80% accuracy while keeping 221 detections. At 80% or better, the highest count was 178. Requiring the exact same 221 customers retained the original as the best accuracy tie. The training-fold leader differed from the validation winner. The nine extra correct decisions may reflect sampling variation and selection across many trials. Validate on fresh accounts before replacing the original model.
