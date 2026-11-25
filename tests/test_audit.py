import duckdb
import pandas as pd

from churn import audit


def as_dict(df: pd.DataFrame, key: str, value: str) -> dict:
    return dict(zip(df[key], df[value], strict=True))


def test_duplicates_separates_sheet_overlap_from_repeated_rows(
    con: duckdb.DuckDBPyConnection,
) -> None:
    extra = as_dict(audit.duplicates(con), "kind", "extra_rows")
    assert extra == {"cross_sheet": 1, "within_sheet": 1, "total": 2}


def test_sheet_overlap_counts_rows_of_each_sheet(con: duckdb.DuckDBPyConnection) -> None:
    rows = as_dict(audit.sheet_overlap(con), "sheet", "rows")
    assert rows == {"Year 2009-2010": 1, "Year 2010-2011": 1}


def test_invoice_types(con: duckdb.DuckDBPyConnection) -> None:
    rows = as_dict(audit.invoice_types(con), "invoice_type", "rows")
    assert rows == {"sale": 7, "cancellation (C...)": 1, "adjustment (A...)": 1}


def test_non_product_codes_are_detected(con: duckdb.DuckDBPyConnection) -> None:
    codes = set(audit.non_product_codes(con)["stock_code"])
    assert codes == {"POST", "B"}


def test_quantity_and_price_anomalies(con: duckdb.DuckDBPyConnection) -> None:
    rows = as_dict(audit.quantity_price_anomalies(con), "check_name", "rows")
    assert rows["quantity < 0 on a sale invoice"] == 1
    assert rows["price = 0"] == 1
    assert rows["price < 0"] == 1


def test_missing_values_reports_only_columns_with_gaps(con: duckdb.DuckDBPyConnection) -> None:
    missing = as_dict(audit.missing_values(con), "column", "missing_rows")
    assert missing == {"customer_id": 4}


def test_missing_customer_share_covers_sales_only(con: duckdb.DuckDBPyConnection) -> None:
    share = audit.missing_customer_share(con)
    # 7 sale rows: 3 without customer (overlap copy x2, zero-price adjustment), 4 with.
    assert as_dict(share, "customer_id_missing", "rows") == {False: 4, True: 3}


def test_to_markdown_formats_numbers_and_booleans() -> None:
    df = pd.DataFrame({"name": ["a"], "count": [1234], "share": [12.5], "flag": [True]})
    assert audit.to_markdown(df).splitlines() == [
        "| name | count | share | flag |",
        "|---|---|---|---|",
        "| a | 1,234 | 12.5 | yes |",
    ]


def test_report_contains_every_section(con: duckdb.DuckDBPyConnection) -> None:
    report = audit.render_report(con)
    for title, _, _ in audit.SECTIONS:
        assert f"## {title}" in report
