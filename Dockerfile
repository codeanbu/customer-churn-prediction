FROM python:3.11-slim

WORKDIR /app

# XGBoost needs the OpenMP runtime on Debian.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home churn

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY streamlit_app.py sample.csv ./

USER churn
EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
