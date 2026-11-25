from pathlib import Path

import pandas as pd
import pytest

from churn.ingest import (
    download_dataset,
    load_into_duckdb,
    read_raw_transactions,
    write_parquet,
)

EXPECTED_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
    "source_sheet",
    "source_row",
]


def test_read_keeps_every_row_of_every_sheet(raw_df: pd.DataFrame) -> None:
    assert len(raw_df) == 9
    assert raw_df["source_sheet"].value_counts().to_dict() == {
        "Year 2009-2010": 5,
        "Year 2010-2011": 4,
    }


def test_read_normalizes_names_and_types(raw_df: pd.DataFrame) -> None:
    assert list(raw_df.columns) == EXPECTED_COLUMNS
    assert raw_df["quantity"].dtype == "int64"
    assert raw_df["price"].dtype == "float64"
    assert pd.api.types.is_datetime64_any_dtype(raw_df["invoice_date"])
    assert raw_df["customer_id"].dtype == "Int64"


def test_read_keeps_codes_as_text_without_float_suffix(raw_df: pd.DataFrame) -> None:
    assert raw_df.loc[0, "invoice"] == "489434"
    assert raw_df.loc[0, "stock_code"] == "85048"
    assert raw_df.loc[2, "invoice"] == "C489449"
    assert raw_df.loc[0, "customer_id"] == 13085


def test_read_keeps_missing_customer_as_null(raw_df: pd.DataFrame) -> None:
    assert raw_df["customer_id"].isna().sum() == 4


def test_read_records_excel_row_number(raw_df: pd.DataFrame) -> None:
    first_sheet = raw_df[raw_df["source_sheet"] == "Year 2009-2010"]
    assert first_sheet["source_row"].tolist() == [2, 3, 4, 5, 6]


def test_read_rejects_sheet_with_missing_column(
    tmp_path: Path, raw_sheets: dict[str, pd.DataFrame], xlsx_zip_writer
) -> None:
    raw_sheets["Year 2010-2011"] = raw_sheets["Year 2010-2011"].drop(columns="Country")
    broken = xlsx_zip_writer(tmp_path / "broken.zip", raw_sheets)
    with pytest.raises(ValueError, match="Country"):
        read_raw_transactions(broken)


def test_download_skips_existing_file(raw_zip: Path) -> None:
    # An unreachable URL proves no network call is made when the file exists.
    assert download_dataset("http://unreachable.invalid/data.zip", raw_zip) == raw_zip


def test_download_copies_a_valid_zip(tmp_path: Path, raw_zip: Path) -> None:
    dest = tmp_path / "downloaded" / "data.zip"
    download_dataset(raw_zip.as_uri(), dest)
    assert dest.read_bytes() == raw_zip.read_bytes()


def test_download_rejects_non_zip_and_leaves_nothing(tmp_path: Path) -> None:
    not_a_zip = tmp_path / "page.html"
    not_a_zip.write_text("<html>maintenance</html>")
    dest = tmp_path / "out" / "data.zip"
    with pytest.raises(ValueError, match="not a zip"):
        download_dataset(not_a_zip.as_uri(), dest)
    assert list(dest.parent.iterdir()) == []


def test_parquet_and_duckdb_round_trip(tmp_path: Path, raw_df: pd.DataFrame) -> None:
    parquet = write_parquet(raw_df, tmp_path / "interim" / "raw.parquet")
    rows = load_into_duckdb(parquet, tmp_path / "warehouse.duckdb", table="raw.online_retail")
    assert rows == len(raw_df)
    # Loading twice replaces the table instead of appending.
    assert load_into_duckdb(parquet, tmp_path / "warehouse.duckdb") == len(raw_df)
