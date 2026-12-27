# Retention Workspace

[![CI](https://github.com/codeanbu/customer-churn-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/codeanbu/customer-churn-prediction/actions/workflows/ci.yml)

A telecom analyst can assess a single account, sort and filter a portfolio, or explore the ten inputs the churn model relies on most. The app uses one saved XGBoost pipeline through FastAPI. On 1,057 held-out accounts, it identified 203 of 281 customers who churned. Of 364 alerts, 161 were false alarms.

Based on the [Customer Churn Prediction System project statement](https://docs.google.com/document/d/1rwubdjpiG43OkStc1WYICHRu-o5E-19azU7Haa-YIlI/edit?usp=sharing). The [requirements checklist](reports/checklist.md) maps each requirement to local evidence and lists the remaining public checks.

## Live demo

[Open Streamlit](https://codeanbu-churn.onrender.com) | [FastAPI docs](https://codeanbu-churn-api.onrender.com/docs) | [API health](https://codeanbu-churn-api.onrender.com/health) | [Sample CSV](sample.csv)

Both services run on [Render Free](https://render.com/docs/free) and can sleep independently after 15 minutes of inactivity. Open API health first and wait for `ok`. If the app is waking up, allow about a minute before retrying.

The [API base URL](https://codeanbu-churn-api.onrender.com/) redirects to the interactive Swagger documentation at `/docs`.

Use the two demo accounts only. The API logs submitted account fields and predictions. In **Portfolio**, upload the sample CSV and select **Score portfolio**. Expect 9945-PSVIP at 1.47% (Low, No) and 2325-NBPZG at 72.35% (Medium, Yes).

## Run on Windows

Use Python 3.11 and PowerShell in the repository root. For a fresh checkout, create the environment once.

~~~powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

In the first terminal start the API.

~~~powershell
.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
~~~

In a second terminal in the same directory start the interface.

~~~powershell
$env:CHURN_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
~~~

Open [Retention Workspace](http://127.0.0.1:8501), [health](http://127.0.0.1:8000/health) and [interactive API docs](http://127.0.0.1:8000/docs). Stop each server with Ctrl+C. The app uses sample data. Do not enter private customer information because the API logs the submitted fields, predictions, UTC timestamp and elapsed milliseconds.

## Try all three workflows

1. **Customer** — Load either example, then select **Assess churn risk**. The score ring shows the churn estimate. The result explains the distance from the Yes cutoff in percentage points and suggests an outreach priority. Low is below 56.06%, Medium starts at 56.06%, and High starts at 78.03%. Medium and High return Yes. Displayed cutoffs are rounded. The API uses [full precision](artifacts/model_settings.json).
2. **Portfolio** — Download [the sample](sample.csv), upload it and select **Score portfolio**. The summary shows risk counts, shares and the mean model score across the upload. The risk filter and score sort change the table only. The full download retains all rows and original customer IDs. Import IDs as text in spreadsheet software to retain leading zeros.
3. **Churn drivers** — Change the number of bars and hover for the average drop in validation average precision after shuffling each input. These describe overall model reliance, not individual causes.

The [Pydantic schema](src/schemas.py) defines 19 input fields. Upload UTF-8 CSV files with unique column names and the same field count on each row. Use the exact category spellings and 0 or 1 for SeniorCitizen. TotalCharges may be blank. The UI excludes IDs and target labels from scoring. POST /predict takes one JSON object. POST /predict/batch takes a nonempty array and returns a result per input, in order. GET /health returns status ok. Invalid requests return HTTP 422.

## Model and reproduction

The [IBM Telco Customer Churn sample on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) is the only dataset. For notebook runs, download and extract the linked dataset, create `data/raw/` and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` there. The app and tests run without the full dataset. The CSV contains 7,043 records, including 11 new accounts with blank accumulated charges. The stratified 70/15/15 split uses seed 42. Scikit-learn fits transformations inside each fold. The shared [pipeline](src/preprocessing.py) adds tenure group, add-on count and average monthly spend. It applies median imputation, scaling and one-hot encoding.

Tuned XGBoost won on validation average precision (0.6438). Validation F1 determined the Yes cutoff. The held-out scores were 77.39% accuracy, 0.8341 ROC-AUC, 0.6548 trapezoidal PR-AUC, 0.6558 average precision and 72.24% recall. See the [model report](reports/model_report.md) for all three families and trade-offs. Treat scores as prioritization estimates until calibration is assessed on new data.

The API loads the trusted [saved pipeline](artifacts/churn_pipeline.joblib) and settings at startup. No retraining is needed for the app. For independent reproduction, install the extra notebook dependencies, then run either notebook in a Python 3.11 kernel using this environment. To execute both noninteractively from the repository root, use:

~~~powershell
$env:PYTHONUTF8 = "1"
$env:Path = "$PWD\.venv\Scripts;$env:Path"
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.venv\Scripts\jupyter-execute.exe notebooks/01_data_cleaning_and_eda.ipynb
.venv\Scripts\jupyter-execute.exe notebooks/02_training_and_evaluation.ipynb
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///reproduction/mlflow.db --host 127.0.0.1 --port 5000 --workers 1
~~~

Open [MLflow model training runs](http://127.0.0.1:5000/#/experiments/1/runs?startTime=ALL&workflowType=machine_learning). Training creates its own SQLite database and run artifacts in reproduction/. Each execution creates six new run IDs. The app has no customer database. Use the two notebooks in notebooks/ for safe reruns.

- [Exploration and five findings](notebooks/01_data_cleaning_and_eda.ipynb) and [training and evaluation](notebooks/02_training_and_evaluation.ipynb)
- [Additional optimization study](reports/optimization.md) and [validation results](reports/optimization_results.csv). No candidate reached 80% accuracy while matching the original validation detection count. The application still uses the original pipeline.
- [Run screenshot](reports/mlflow_runs.png), [metrics, parameters and model hashes](reports/mlflow_runs.csv), [feature importance](artifacts/feature_importance.csv)
- [Architecture and logs](reports/architecture.md), [one-page case study](reports/case_study.pdf), [PowerPoint](presentation/Telecom_Churn.pptx), [demo script](presentation/demo.md)
- [Readiness checklist](reports/checklist.md)

## Local verification and credits

Run `.venv\Scripts\python.exe -m pytest -q` from the project root. The [workflow](.github/workflows/ci.yml) runs pytest on pushes and pull requests. See the [GitHub Actions runs](https://github.com/codeanbu/customer-churn-prediction/actions/workflows/ci.yml) for the latest test results.

The project uses pandas, scikit-learn, XGBoost, joblib, MLflow, FastAPI, Pydantic, Uvicorn, Streamlit, Altair, Requests and pytest. The original project supplied the model, schema, training logic and Retention Workspace design. OpenAI Codex assisted with interface revisions, verification and review materials. No third-party tutorial code was copied in this revision.

## Run locally with Docker

Use Docker Desktop in Linux container mode. Run the following commands in
PowerShell from the project root. The image uses Python 3.11, the pinned
requirements and the saved XGBoost pipeline. Training data is excluded.

**Verified locally** with Docker Engine 29.10.2 on WSL 2. Both services ran
from the same image. Health, API docs, both example scores, invalid inputs,
the filtered portfolio's full CSV download and the ten-driver chart passed.

Use the build and run commands below for the first setup. If the containers
already exist and are stopped, start them with `docker start churn-api churn-ui`.
Check their status with `docker ps`.

### Build and start FastAPI

```powershell
docker version
docker build -t telecom-churn:local .
docker network create churn-net
docker run -d --name churn-api --network churn-net -p 127.0.0.1:18000:8000 telecom-churn:local
```

Allow a few seconds for model loading. Check the API before starting Streamlit.

```powershell
Invoke-RestMethod http://127.0.0.1:18000/health
(Invoke-WebRequest http://127.0.0.1:18000/docs -UseBasicParsing).StatusCode
```

Expect status `ok` and HTTP 200. Open [FastAPI docs](http://127.0.0.1:18000/docs)
to inspect the prediction endpoints.

### Start Streamlit from the same image

```powershell
docker run -d --name churn-ui --network churn-net -p 127.0.0.1:18501:8501 -e CHURN_API_URL=http://churn-api:8000 telecom-churn:local python -m streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true
```

Docker uses host ports 18000 and 18501 so local Python services can also
use 8000 and 8501. Inside the network, Streamlit connects to
`churn-api` on container port 8000.

Open [Streamlit](http://127.0.0.1:18501), select **Portfolio**, upload
[sample.csv](sample.csv), click **Score portfolio**, then **Download all scored
customers**. Check these rows in order in `scored_customers.csv`.

| customerID | churn_probability | risk_level | prediction |
|---|---:|---|---|
| 9945-PSVIP | 0.014749 | Low | No |
| 2325-NBPZG | 0.723534 | Medium | Yes |

Open **Churn drivers** to check the ten-feature chart. Use sample data because
the API logs prediction inputs and results.

### Inspect logs and stop the demo

```powershell
docker logs churn-api
docker logs churn-ui
docker stop churn-ui churn-api
```

To remove the stopped containers and network before a fresh setup, run:

```powershell
docker rm -f churn-ui churn-api
docker network rm churn-net
```
