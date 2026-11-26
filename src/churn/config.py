"""Project paths and constants.

The data directory can be moved with the ``CHURN_DATA_DIR`` environment variable
(useful in Docker, where the package is not installed from the repository).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CHURN_DATA_DIR", PROJECT_ROOT / "data"))

RAW_ZIP_PATH = DATA_DIR / "raw" / "online_retail_ii.zip"
RAW_PARQUET_PATH = DATA_DIR / "interim" / "online_retail_ii.parquet"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_TABLE = "raw.online_retail"

DOCS_DIR = PROJECT_ROOT / "docs"
DBT_DIR = PROJECT_ROOT / "dbt"

# LLM answers, versioned in the repository so the demo runs without a login or key (D-023).
LLM_CACHE_PATH = Path(
    os.environ.get("CHURN_LLM_CACHE", PROJECT_ROOT / "llm_cache" / "retention.jsonl")
)
