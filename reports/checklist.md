# Local readiness and handoff

The [Customer Churn Prediction System project statement](https://docs.google.com/document/d/1rwubdjpiG43OkStc1WYICHRu-o5E-19azU7Haa-YIlI/edit?usp=sharing) and the 20 December assignment email set the scope. The deadline is 28 December 2026. This is an individual review. Be ready to explain each decision and identify any outside assistance.

## Local checks

| Requirement | Local evidence |
|---|---|
| IBM sample, cleaning and EDA | 7,043 unique accounts, 21 columns, 11 blank totals on zero tenure. [EDA](../notebooks/01_data_cleaning_and_eda.ipynb) ran independently with contract, tenure, payment, security and support plots plus five findings. |
| Split and feature engineering | Seed 42, stratified 4,930 / 1,056 / 1,057. The shared preprocessing pipeline computes tenure group, add-on count and monthly spend, excludes ID and target, then imputes, scales and encodes. |
| Training and validation | [Training](../notebooks/02_training_and_evaluation.ipynb) ran separately with class weights, three families, five stratified folds and four randomized candidates per tuned family. Validation AP selected XGBoost. Validation F1 selected the threshold before testing. |
| Experiment tracking | Six finished runs in the archived evidence. An independent rerun also completed all six runs with new IDs. [Screenshot](mlflow_runs.png) and [run IDs, parameters, metrics and model hashes](mlflow_runs.csv). The MLflow assistant configuration endpoint returned 500 during startup. The runs view and search worked. |
| Saved model and report | All three recreated artifacts matched the original bytes. [Report](model_report.md) compares three models and includes curves, matrix, cutoffs and ten drivers. |
| Serving and logs | Health, docs, both scoring routes, negative tenure and overflowing charges (422) and structured timestamp, inputs, outputs and latency checked. |
| UI | Verified both examples, sort, filter, full download with original order and IDs, driver chart and narrower layout. The full download retained both accounts after filtering to one visible row. |
| Tests and dependencies | All 12 pytest cases passed on Python 3.11, including the Swagger redirect, overflow charges, duplicate headers and incorrect row lengths. Pinned Altair directly. Existing environment passed pip check. |
| Packaging | Verified one local image, two Linux containers, hostname routing and 12 passing tests inside the API container. |
| Documentation | [Setup and usage](../README.md), [architecture](architecture.md), [case study](case_study.pdf), [presentation](../presentation/Telecom_Churn.pptx) and [script](../presentation/demo.md) prepared. No application database is needed. Training creates the tracking database. |

## Delivery checklist

- [x] **Docker** — Verified the build, both containers, /health, /docs, sample scores, full CSV export and drivers. See the [local commands](../README.md#run-locally-with-docker).
- [x] **GitHub** - Published the [repository](https://github.com/codeanbu/customer-churn-prediction) with the saved model and sample CSV. The README explains how to obtain the full dataset.
- [x] **CI** - [Python 3.11 tests passed on GitHub Actions](https://github.com/codeanbu/customer-churn-prediction/actions/runs/52088047149). The [latest workflow runs](https://github.com/codeanbu/customer-churn-prediction/actions/workflows/ci.yml?query=branch%3Amain) and README badge track the main branch.
- [x] **Free hosting** - [Streamlit](https://codeanbu-churn.onrender.com) and [FastAPI docs](https://codeanbu-churn-api.onrender.com/docs) on Render Free. Verified health, sample predictions, input rejection, CSV export, drivers and request logs.
- [ ] **Demo** — Record 3–5 minutes on the public services using the script. Verify audio, readability, runtime and link access in a signed-out browser.
- [ ] **Submission** — Check all links and credits. Submit repository, live app, API docs, video and case study by 28 December 2026. Include the PPT, report, architecture, experiment evidence, source and setup instructions. Prepare to explain the system on Demo Day.
