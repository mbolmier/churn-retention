# Serving image (decision D-025): the Streamlit app by default, or the scoring API.
# It serves the versioned batch scores; the training stack (dbt, LightGBM, SHAP, MLflow)
# is not installed.
#
#   docker build -t churn-retention .
#   docker run --rm -p 8501:8501 churn-retention                     # app: http://localhost:8501
#   docker run --rm -p 8000:8000 churn-retention \
#       uvicorn churn.api:app --host 0.0.0.0 --port 8000              # API: http://localhost:8000/docs

# Base image pinned by digest: the tag can move, the digest cannot (same rule as D-004).
FROM python:3.12.16-slim-trixie@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Exact versions exported from uv.lock (CI checks they match), each checked against its hash.
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r app/requirements.txt

# Only the serving code: a missing import fails the CI smoke test instead of shipping.
COPY src/churn/__init__.py src/churn/config.py src/churn/serving.py src/churn/api.py src/churn/
COPY app/streamlit_app.py app/
COPY app_data/scores.parquet app_data/

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
