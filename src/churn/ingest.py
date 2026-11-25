"""Extract and load: Online Retail II zip -> Parquet cache -> DuckDB raw table.

No row is filtered or modified here. Columns are renamed and typed, and each row
keeps its source sheet and Excel row number. Cleaning rules live in dbt (staging),
so the data quality audit measures the data exactly as published.

Usage:
    uv run python -m churn.ingest            # download if needed, build cache, load DuckDB
    uv run python -m churn.ingest --rebuild  # re-read the Excel file even if the cache exists
"""

import argparse
import io
import logging
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from churn import config

logger = logging.getLogger(__name__)

XLSX_NAME = "online_retail_II.xlsx"

COLUMN_NAMES = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}

# Read as text: invoices and stock codes mix digits and letters (C489449, 85123A).
TEXT_COLUMNS = {"Invoice": str, "StockCode": str, "Description": str, "Country": str}


def download_dataset(url: str, dest: Path) -> Path:
    """Download the dataset zip to ``dest`` unless it already exists.

    The file is written to a temporary name first and only renamed once it is a
    valid zip, so an interrupted download never leaves a corrupt archive behind.
    """
    if dest.exists():
        logger.info("Raw zip already present: %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, tmp)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink()
        raise ValueError(f"File downloaded from {url} is not a zip archive")
    tmp_path.replace(dest)
    return dest


def read_raw_transactions(zip_path: Path) -> pd.DataFrame:
    """Read every sheet of the Excel file inside ``zip_path`` into one typed DataFrame."""
    with zipfile.ZipFile(zip_path) as archive:
        xlsx_bytes = archive.read(XLSX_NAME)

    sheets = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None, dtype=TEXT_COLUMNS)

    frames = []
    for sheet_name, sheet in sheets.items():
        missing = set(COLUMN_NAMES) - set(sheet.columns)
        if missing:
            raise ValueError(f"Sheet {sheet_name!r} is missing columns: {sorted(missing)}")
        frame = sheet[list(COLUMN_NAMES)].rename(columns=COLUMN_NAMES)
        frame["source_sheet"] = sheet_name
        # Excel row number (row 1 is the header), to trace any row back to the file.
        frame["source_row"] = frame.index + 2
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    return df.astype(
        {
            "quantity": "int64",
            "price": "float64",
            "invoice_date": "datetime64[us]",
            # Stored as a float in Excel (13085.0) with blanks: nullable integer.
            "customer_id": "Int64",
        }
    )


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_into_duckdb(parquet_path: Path, db_path: Path, table: str = config.RAW_TABLE) -> int:
    """(Re)create ``table`` in the DuckDB file from the Parquet cache. Returns the row count."""
    schema = table.split(".")[0]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        con.execute(
            f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
        (rows,) = con.execute(f"SELECT count(*) FROM {table}").fetchone()
    return rows


def run(rebuild: bool = False) -> int:
    download_dataset(config.DATASET_URL, config.RAW_ZIP_PATH)

    if rebuild or not config.RAW_PARQUET_PATH.exists():
        logger.info("Reading %s (about 30 s)", config.RAW_ZIP_PATH.name)
        df = read_raw_transactions(config.RAW_ZIP_PATH)
        write_parquet(df, config.RAW_PARQUET_PATH)
        logger.info("Parquet cache written: %s (%d rows)", config.RAW_PARQUET_PATH, len(df))
    else:
        logger.info("Using Parquet cache: %s", config.RAW_PARQUET_PATH)

    rows = load_into_duckdb(config.RAW_PARQUET_PATH, config.WAREHOUSE_PATH)
    logger.info("Loaded %d rows into %s (%s)", rows, config.RAW_TABLE, config.WAREHOUSE_PATH)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rebuild", action="store_true", help="re-read the Excel file even if cached"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
