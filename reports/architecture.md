# System architecture

```mermaid
flowchart LR
  A[Retention analyst] --> B[Streamlit form or CSV]
  B -->|Validated fields only| C[FastAPI predict or batch]
  C --> D[Customer schema]
  D --> E[Saved preprocessing and XGBoost]
  E --> F[Saved threshold and risk bands]
  F --> L[Request log with timestamp, inputs, predictions and latency]
  F -->|Ordered scores| B
  B --> G[CSV with original IDs]
  H[IBM Telco CSV] --> I[Stratified split and training]
  I --> J[(MLflow runs)]
  I -->|joblib| E
  I -->|model_settings.json| F
  I -->|Validation permutation importance| K[feature_importance.csv]
  K --> B
```

The Streamlit server calls the API over HTTP. IDs stay in the uploaded table. The API loads the pipeline and settings once at startup. Each prediction request logs the time, input fields, results and duration. The chart reads the matching feature CSV without sending a prediction request. Use the same artifact version on both services.
