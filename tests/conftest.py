"""Synthetic Online Retail II file: 9 rows, each data quality trap appears exactly once."""

import io
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from churn import config
from churn.ingest import XLSX_NAME, read_raw_transactions

COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
NAN = float("nan")
ts = pd.Timestamp

SHEET_2009 = [
    (489434, 85048, "LED BOX", 12, ts("2009-12-01 07:45"), 6.95, 13085.0, "United Kingdom"),
    # exact duplicate of the row above, inside the same sheet
    (489434, 85048, "LED BOX", 12, ts("2009-12-01 07:45"), 6.95, 13085.0, "United Kingdom"),
    # cancellation
    ("C489449", 22087, "PAPER BUNTING", -12, ts("2009-12-01 10:33"), 2.95, 16321.0, "Australia"),
    # non-product code
    (489460, "POST", "POSTAGE", 1, ts("2009-12-01 10:46"), 18.0, 12682.0, "France"),
    # no customer, dated in the period covered by both sheets
    (489500, 21232, "TEACUP", 6, ts("2010-12-02 09:00"), 1.25, NAN, "United Kingdom"),
]
SHEET_2010 = [
    # copy of the last row of the previous sheet (overlap)
    (489500, 21232, "TEACUP", 6, ts("2010-12-02 09:00"), 1.25, NAN, "United Kingdom"),
    (536365, "85123A", "WHITE HEART", 6, ts("2011-01-05 08:26"), 2.55, 17850.0, "United Kingdom"),
    # bad-debt adjustment, negative price, non-product code
    ("A563185", "B", "Adjust bad debt", 1, ts("2011-08-12 14:50"), -11062.06, NAN, "UK"),
    # negative quantity on a sale invoice, zero price, no customer
    (536400, 22423, "REGENCY CAKESTAND", -5, ts("2011-02-01 10:00"), 0.0, NAN, "United Kingdom"),
]


def write_xlsx_zip(path: Path, sheets: dict[str, pd.DataFrame]) -> Path:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(XLSX_NAME, buffer.getvalue())
    return path


@pytest.fixture
def xlsx_zip_writer():
    """Lets a test build its own variant of the raw file."""
    return write_xlsx_zip


@pytest.fixture
def raw_sheets() -> dict[str, pd.DataFrame]:
    return {
        "Year 2009-2010": pd.DataFrame(SHEET_2009, columns=COLUMNS),
        "Year 2010-2011": pd.DataFrame(SHEET_2010, columns=COLUMNS),
    }


@pytest.fixture
def raw_zip(tmp_path: Path, raw_sheets: dict[str, pd.DataFrame]) -> Path:
    return write_xlsx_zip(tmp_path / "online_retail_ii.zip", raw_sheets)


@pytest.fixture
def raw_df(raw_zip: Path) -> pd.DataFrame:
    return read_raw_transactions(raw_zip)


@pytest.fixture
def con(raw_df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.register("raw_df", raw_df)
    schema = config.RAW_TABLE.split(".")[0]
    connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(f"CREATE TABLE {config.RAW_TABLE} AS SELECT * FROM raw_df")
    yield connection
    connection.close()
