"""Data quality audit of the raw Online Retail II table.

Each check is a function that takes a DuckDB connection and returns a small
DataFrame, so checks can be unit-tested on synthetic data. ``main`` runs them all
on the warehouse and writes ``docs/data_audit.md``.

Usage:
    uv run python -m churn.audit
"""

import numbers
from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd

from churn import config

T = config.RAW_TABLE

# A product code is 5 digits optionally followed by letters (85123A, 15056BL).
# Anything else (POST, M, BANK CHARGES, AMAZONFEE...) is a service or accounting line.
PRODUCT_CODE_REGEX = r"^[0-9]{5}[A-Za-z]*$"

BUSINESS_COLUMNS = (
    "invoice, stock_code, description, quantity, invoice_date, price, customer_id, country"
)

INVOICE_TYPE_SQL = """
    CASE
        WHEN invoice LIKE 'C%' THEN 'cancellation (C...)'
        WHEN invoice LIKE 'A%' THEN 'adjustment (A...)'
        WHEN regexp_matches(invoice, '^[0-9]+$') THEN 'sale'
        ELSE 'other'
    END
"""


def _df(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def overview(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT source_sheet AS sheet,
               count(*) AS rows,
               count(DISTINCT invoice) AS invoices,
               count(DISTINCT customer_id) AS customers,
               min(invoice_date) AS first_date,
               max(invoice_date) AS last_date
        FROM {T} GROUP BY ALL
        UNION ALL
        SELECT 'all', count(*), count(DISTINCT invoice), count(DISTINCT customer_id),
               min(invoice_date), max(invoice_date)
        FROM {T}
        ORDER BY sheet = 'all', sheet
        """,
    )


def missing_values(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    columns = [c.strip() for c in BUSINESS_COLUMNS.split(",")]
    selects = ", ".join(f"count(*) FILTER (WHERE {c} IS NULL) AS {c}" for c in columns)
    wide = _df(con, f"SELECT count(*) AS total, {selects} FROM {T}")
    total = int(wide.loc[0, "total"])
    long = wide.drop(columns="total").T.reset_index()
    long.columns = ["column", "missing_rows"]
    long["missing_pct"] = (100 * long["missing_rows"] / total).round(2)
    return long[long["missing_rows"] > 0].reset_index(drop=True)


def missing_customer_share(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Share of rows and of gross sales revenue that cannot be tied to a customer."""
    return _df(
        con,
        f"""
        SELECT customer_id IS NULL AS customer_id_missing,
               count(*) AS rows,
               round(100 * count(*) / sum(count(*)) OVER (), 2) AS rows_pct,
               round(sum(quantity * price), 0) AS revenue,
               round(100 * sum(quantity * price) / sum(sum(quantity * price)) OVER (), 2)
                   AS revenue_pct
        FROM {T}
        WHERE {INVOICE_TYPE_SQL} = 'sale'
        GROUP BY ALL ORDER BY ALL
        """,
    )


def invoice_types(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT {INVOICE_TYPE_SQL} AS invoice_type,
               count(*) AS rows,
               count(DISTINCT invoice) AS invoices,
               count(*) FILTER (WHERE quantity < 0) AS negative_quantity_rows,
               round(sum(quantity * price), 0) AS revenue
        FROM {T} GROUP BY ALL ORDER BY rows DESC
        """,
    )


def quantity_price_anomalies(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT 'quantity < 0 on a sale invoice' AS check_name,
               count(*) FILTER (WHERE quantity < 0 AND {INVOICE_TYPE_SQL} = 'sale') AS rows,
               count(*) FILTER (WHERE quantity < 0 AND {INVOICE_TYPE_SQL} = 'sale'
                                AND customer_id IS NOT NULL) AS rows_with_customer
        FROM {T}
        UNION ALL
        SELECT 'price = 0',
               count(*) FILTER (WHERE price = 0),
               count(*) FILTER (WHERE price = 0 AND customer_id IS NOT NULL)
        FROM {T}
        UNION ALL
        SELECT 'price < 0',
               count(*) FILTER (WHERE price < 0),
               count(*) FILTER (WHERE price < 0 AND customer_id IS NOT NULL)
        FROM {T}
        """,
    )


def non_product_codes(con: duckdb.DuckDBPyConnection, limit: int = 20) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT stock_code,
               mode(description) AS description,
               count(*) AS rows,
               count(*) FILTER (WHERE customer_id IS NOT NULL) AS rows_with_customer,
               round(sum(quantity * price), 0) AS revenue
        FROM {T}
        WHERE NOT regexp_matches(stock_code, '{PRODUCT_CODE_REGEX}')
        GROUP BY ALL ORDER BY rows DESC LIMIT {limit}
        """,
    )


def non_product_totals(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT count(DISTINCT stock_code) AS codes,
               count(*) AS rows,
               round(100 * count(*) / (SELECT count(*) FROM {T}), 2) AS rows_pct
        FROM {T}
        WHERE NOT regexp_matches(stock_code, '{PRODUCT_CODE_REGEX}')
        """,
    )


def sheet_overlap(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Rows of each sheet that fall inside the period covered by both sheets."""
    return _df(
        con,
        f"""
        WITH bounds AS (
            SELECT max(first_date) AS overlap_start, min(last_date) AS overlap_end
            FROM (SELECT source_sheet, min(invoice_date) AS first_date,
                         max(invoice_date) AS last_date
                  FROM {T} GROUP BY ALL)
        )
        SELECT t.source_sheet AS sheet, b.overlap_start, b.overlap_end, count(*) AS rows
        FROM {T} t, bounds b
        WHERE t.invoice_date BETWEEN b.overlap_start AND b.overlap_end
        GROUP BY ALL ORDER BY sheet
        """,
    )


def duplicates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Extra copies of rows identical on every business column.

    ``cross_sheet`` counts rows present in both sheets (the overlap). ``within_sheet``
    counts repeated rows inside a single sheet, after the overlap is set aside.
    """
    return _df(
        con,
        f"""
        WITH per_sheet AS (
            SELECT {BUSINESS_COLUMNS}, source_sheet, count(*) AS copies
            FROM {T} GROUP BY ALL
        ),
        per_row AS (
            SELECT {BUSINESS_COLUMNS},
                   count(*) AS sheets,
                   sum(copies) AS copies,
                   max(copies) AS max_copies_in_one_sheet
            FROM per_sheet GROUP BY ALL
        )
        SELECT 'cross_sheet' AS kind,
               count(*) FILTER (WHERE sheets > 1) AS distinct_rows,
               coalesce(sum(copies - max_copies_in_one_sheet) FILTER (WHERE sheets > 1), 0)
                   AS extra_rows
        FROM per_row
        UNION ALL
        SELECT 'within_sheet',
               count(*) FILTER (WHERE max_copies_in_one_sheet > 1),
               coalesce(sum(max_copies_in_one_sheet - 1), 0)
        FROM per_row
        UNION ALL
        SELECT 'total', count(*) FILTER (WHERE copies > 1), coalesce(sum(copies - 1), 0)
        FROM per_row
        """,
    )


def customers_by_country(con: duckdb.DuckDBPyConnection, limit: int = 10) -> pd.DataFrame:
    return _df(
        con,
        f"""
        SELECT country,
               count(DISTINCT customer_id) AS customers,
               round(sum(quantity * price), 0) AS revenue,
               round(100 * sum(quantity * price) / sum(sum(quantity * price)) OVER (), 1)
                   AS revenue_pct
        FROM {T}
        WHERE customer_id IS NOT NULL
        GROUP BY ALL ORDER BY customers DESC LIMIT {limit}
        """,
    )


def to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""

    def fmt(value: object) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d %H:%M")
        if isinstance(value, numbers.Integral):
            return f"{value:,}"
        if isinstance(value, numbers.Real):
            return f"{value:,.2f}".rstrip("0").rstrip(".")
        return "" if pd.isna(value) else str(value)

    header = "| " + " | ".join(df.columns) + " |"
    separator = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, separator, *rows])


SECTIONS: list[tuple[str, str, Callable[[duckdb.DuckDBPyConnection], pd.DataFrame]]] = [
    ("Overview", "Rows, invoices and customers per Excel sheet.", overview),
    (
        "Sheet overlap",
        "Both sheets cover the start of December 2010: rows dated inside that window. "
        "Compare with `cross_sheet` in the next table to see whether the overlap is a copy.",
        sheet_overlap,
    ),
    (
        "Duplicates",
        "Extra copies of rows identical on every business column.",
        duplicates,
    ),
    ("Missing values", "Columns with at least one missing value.", missing_values),
    (
        "Sales without a customer",
        "Sale rows (not cancellations or adjustments) without a Customer ID, "
        "and their share of gross revenue (quantity x price).",
        missing_customer_share,
    ),
    (
        "Invoice types",
        "Cancellations start with C, bad-debt adjustments with A.",
        invoice_types,
    ),
    ("Quantity and price anomalies", "", quantity_price_anomalies),
    (
        "Non-product stock codes (totals)",
        f"Stock codes not matching `{PRODUCT_CODE_REGEX}`.",
        non_product_totals,
    ),
    ("Non-product stock codes (top 20)", "", non_product_codes),
    (
        "Customers by country (top 10)",
        "Rows with a Customer ID only. Net revenue (cancellations included).",
        customers_by_country,
    ),
]


def render_report(con: duckdb.DuckDBPyConnection) -> str:
    parts = [
        "# Data quality audit: Online Retail II (raw)",
        "",
        f"Generated by `uv run python -m churn.audit` from `{T}`. "
        "Raw data, before any cleaning. Revenue = quantity x price, in GBP.",
    ]
    for title, description, check in SECTIONS:
        parts += ["", f"## {title}", ""]
        if description:
            parts += [description, ""]
        parts.append(to_markdown(check(con)))
    return "\n".join(parts) + "\n"


def main() -> None:
    output = config.DOCS_DIR / "data_audit.md"
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        report = render_report(con)
    Path(output).write_text(report, encoding="utf-8")
    print(f"Audit written to {output}")


if __name__ == "__main__":
    main()
