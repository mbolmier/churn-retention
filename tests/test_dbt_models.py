"""dbt models run end to end on a small synthetic warehouse.

Setting: N = 30 days, cutoffs from 2011-01-01, data up to 2011-06-30, so
train = Jan..Apr, validation = May, test = June, score = 2011-07-01.
"""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from churn import eda
from churn.transform import run_dbt

HORIZON = 30
DBT_VARS = {
    "churn_horizon_days": HORIZON,
    "first_cutoff": "2011-01-01",
    "data_end_date": "2011-06-30",
}
ts = pd.Timestamp


def line(
    invoice,
    customer,
    day,
    quantity=10,
    price=2.0,
    code="22222",
    country="United Kingdom",
    sheet="A",
    row=0,
    hour=10,
):
    return {
        "invoice": invoice,
        "stock_code": code,
        "description": "ITEM",
        "quantity": quantity,
        "invoice_date": ts(day) + pd.Timedelta(hours=hour),
        "price": price,
        "customer_id": customer,
        "country": country,
        "source_sheet": sheet,
        "source_row": row,
    }


def raw_rows() -> list[dict]:
    rows = []
    # Customer 1 buys every month (and on the last day of the data), two products and prices.
    for i, day in enumerate(
        ["2010-12-15", "2011-01-15", "2011-02-15", "2011-03-15", "2011-04-15", "2011-05-15"]
        + ["2011-06-15", "2011-06-30"]
    ):
        code, price = ("85123A", 3.5) if i % 2 else ("22222", 2.0)
        rows.append(line(f"1{i:03d}", 1, day, code=code, price=price))
    # ...and cancels part of an order on a cutoff day, at midnight.
    rows.append(line("C1100", 1, "2011-05-01", quantity=-2, hour=0))
    # Customer 2 stops after February: churned at the 2011-03-01 cutoff. The purchase on
    # 2011-03-31 = cutoff + N falls outside the label window [03-01, 03-31).
    rows += [
        line("2001", 2, "2011-01-10"),
        line("2002", 2, "2011-02-20"),
        line("2004", 2, "2011-03-31"),
    ]
    # Customer 3 buys once, then cancels part of the order before the next cutoff.
    rows += [line("3001", 3, "2011-03-05"), line("C3002", 3, "2011-03-20", quantity=-4)]
    # Customer 4: an April purchase is cancelled after the 2011-05-01 cutoff, and the
    # next purchase comes from another country.
    rows += [
        line("4001", 4, "2011-04-10"),
        line("C4002", 4, "2011-05-15", quantity=-10),
        line("4003", 4, "2011-05-20", country="France"),
    ]
    # Customer 6 buys on a cutoff day, at midnight: it belongs to the label window only.
    rows += [line("6001", 6, "2011-03-20"), line("6002", 6, "2011-04-01", hour=0)]
    # Manual cancellation lines (stock code M on a C invoice): dropped by staging as
    # non-products, but subtracted from the customer value (D-021) and counted as
    # cancellations by the features (D-027). Customer 3 before the 04-01 cutoff (and a copy
    # in the other sheet), customer 4 after the 05-01 cutoff, larger than its sales.
    manual_3 = line("C3003", 3, "2011-03-25", quantity=-1, price=5.0, code="M")
    rows += [
        manual_3,
        {**manual_3, "source_sheet": "B"},
        line("C4004", 4, "2011-05-25", quantity=-1, price=100.0, code="M"),
    ]
    # Customer 1: a Manual line on the same invoice as its product cancellation, at midnight
    # on the 05-01 cutoff day: one cancelled invoice, seen from the next cutoff only. Another
    # Manual line falls in the label window of the 06-01 (test) cutoff.
    rows += [
        line("C1100", 1, "2011-05-01", quantity=-1, price=3.0, code="M", hour=0),
        line("C1200", 1, "2011-06-20", quantity=-1, price=7.0, code="M"),
    ]
    # Customer 7 (like customer 15098 in the real data, D-021): a 600 GBP order cancelled an
    # hour later by a Manual line on an invoice of its own. A Manual sale line (M on a sale
    # invoice) the same day is neither a product nor a cancellation: it stays out.
    rows += [
        line("7001", 7, "2011-04-05", quantity=60, price=10.0),
        line("C7002", 7, "2011-04-05", quantity=-1, price=600.0, code="M", hour=11),
        line("7003", 7, "2011-04-05", quantity=1, price=50.0, code="M"),
    ]
    # Noise that staging must remove.
    rows += [
        {**rows[1], "source_row": 1},  # exact copy in the same sheet
        {**rows[2], "source_sheet": "B"},  # copy in the other sheet
        line("2003", 2, "2011-03-10", code="POST"),  # postage is not a purchase
        line("9001", None, "2011-03-10"),  # unknown customer
        line("A9002", 5, "2011-04-20", price=-100.0),  # bad-debt adjustment
        line("5001", 5, "2011-02-01", price=0.0),  # free line
    ]
    return rows


def build_warehouse(path: Path, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows).astype({"customer_id": "Int64"})
    with duckdb.connect(str(path)) as con:
        con.register("df", df)
        con.execute("CREATE SCHEMA raw")
        con.execute("CREATE TABLE raw.online_retail AS SELECT * FROM df")
    return path


def query(path: Path, sql: str) -> pd.DataFrame:
    with duckdb.connect(str(path)) as con:
        return con.execute(sql).df()


@pytest.fixture(scope="module")
def warehouse(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("dbt_full")
    path = build_warehouse(work / "warehouse.duckdb", raw_rows())
    run_dbt(["build"], warehouse=path, dbt_vars=DBT_VARS, work_dir=work)
    return path


def dataset(warehouse: Path) -> pd.DataFrame:
    return query(warehouse, "SELECT * FROM marts.churn_dataset ORDER BY cutoff_date, customer_id")


def row(df: pd.DataFrame, customer: int, cutoff: str) -> pd.Series:
    match = df[(df["customer_id"] == customer) & (df["cutoff_date"] == ts(cutoff))]
    assert len(match) == 1, f"customer {customer} not scored at {cutoff}"
    return match.iloc[0]


def test_staging_applies_the_cleaning_rules(warehouse: Path) -> None:
    stg = query(warehouse, "SELECT * FROM staging.stg_transactions")
    # 33 raw rows - 2 copies - POST - no customer - adjustment - free line - 7 Manual lines
    assert len(stg) == 20
    assert set(stg["customer_id"]) == {1, 2, 3, 4, 6, 7}
    assert stg["is_cancellation"].sum() == 3
    assert "M" not in set(stg["stock_code"])


def test_cutoff_roles_match_the_python_budget(warehouse: Path) -> None:
    cutoffs = query(warehouse, "SELECT * FROM intermediate.int_cutoffs ORDER BY cutoff_date")
    budget = eda.cutoff_budget(HORIZON, ts("2011-06-30"), ts("2011-01-01"))
    by_split = cutoffs.groupby("split")["cutoff_date"].apply(lambda s: list(pd.to_datetime(s)))
    assert by_split["train"] == budget.train_cutoffs
    assert by_split["validation"] == [budget.validation_cutoff]
    assert by_split["test"] == [budget.test_cutoff]
    assert by_split["score"] == [ts("2011-07-01")]


def test_population_and_labels_match_the_python_analysis(warehouse: Path) -> None:
    """Two independent implementations of D-010 (SQL here, pandas in churn.eda) agree."""
    df = dataset(warehouse)
    with duckdb.connect(str(warehouse)) as con:
        days = eda.purchase_days(con)
    for cutoff, group in df[df["split"] != "score"].groupby("cutoff_date"):
        stats = eda.label_stats(days, ts(cutoff), HORIZON, lookback_days=HORIZON)
        assert len(group) == stats["active"]
        assert group["churned"].mean() == pytest.approx(stats["churn_rate"])


def test_known_labels(warehouse: Path) -> None:
    df = dataset(warehouse)
    assert row(df, 2, "2011-03-01")["churned"]  # the 03-31 purchase is outside the window
    assert row(df, 3, "2011-04-01")["churned"]  # one-time buyer who never returns
    assert not row(df, 4, "2011-05-01")["churned"]  # buys again on 05-20
    assert not row(df, 1, "2011-06-01")["churned"]
    assert not row(df, 6, "2011-04-01")["churned"]  # buys on the cutoff day itself
    # An order cancelled the same day is still a purchase: customer 7 is scored, and churns.
    assert row(df, 7, "2011-05-01")["churned"]
    assert df.loc[df["split"] == "score", "churned"].isna().all()


def test_features_on_known_customers(warehouse: Path) -> None:
    df = dataset(warehouse)
    one_timer = row(df, 3, "2011-04-01")
    assert one_timer["is_one_time_buyer"]
    assert one_timer["recency_days"] == 27  # 2011-03-05 -> 2011-04-01
    assert one_timer["sales_90d"] == 20.0
    # A product cancellation (8) and a Manual one (5, its copy removed): two invoices.
    assert one_timer["n_cancelled_invoices_180d"] == 2
    assert one_timer["cancelled_amount_180d"] == 8.0 + 5.0
    assert one_timer["cancellation_rate_180d"] == pytest.approx(13.0 / 20.0)
    assert pd.isna(one_timer["avg_days_between_purchases"])

    regular = row(df, 1, "2011-03-01")
    assert regular["n_purchase_days_180d"] == 3  # 12-15, 01-15, 02-15 (copies removed)
    assert regular["avg_days_between_purchases"] == pytest.approx(31.0)
    assert regular["tenure_days_capped"] == 76
    assert regular["n_distinct_products_180d"] == 2
    assert regular["sales_90d"] == 20.0 + 35.0 + 20.0

    # A purchase on the cutoff day belongs to the label window, not to the features.
    assert row(df, 6, "2011-04-01")["recency_days"] == 12  # 2011-03-20 -> 2011-04-01


def test_history_features_are_capped_at_180_days(warehouse: Path) -> None:
    df = dataset(warehouse)
    assert df["tenure_days_capped"].max() <= 180
    # At the scoring date 2011-07-01, customer 1 first bought 198 days earlier (2010-12-15),
    # so tenure is capped and the 180-day counts ignore that first purchase.
    score = row(df, 1, "2011-07-01")
    assert score["tenure_days_capped"] == 180
    assert score["n_purchase_days_180d"] == 7


def test_cancellations_count_at_their_own_date(warehouse: Path) -> None:
    df = dataset(warehouse)
    # The April purchase is cancelled on 05-15, and a Manual line follows on 05-25: both are
    # invisible at the 05-01 cutoff...
    assert row(df, 4, "2011-05-01")["n_cancelled_invoices_180d"] == 0
    assert row(df, 4, "2011-05-01")["cancelled_amount_180d"] == 0.0
    # ...visible at the 06-01 cutoff, without erasing the April purchase.
    assert row(df, 4, "2011-06-01")["n_cancelled_invoices_180d"] == 2
    assert row(df, 4, "2011-06-01")["cancelled_amount_180d"] == 20.0 + 100.0
    assert row(df, 4, "2011-06-01")["n_purchase_days_180d"] == 2
    # Cancellation lines dated on the cutoff day itself (a product and a Manual line of the
    # same invoice) are not before the cutoff; at the next one, the invoice counts once.
    assert row(df, 1, "2011-05-01")["n_cancelled_invoices_180d"] == 0
    assert row(df, 1, "2011-05-01")["cancelled_amount_180d"] == 0.0
    assert row(df, 1, "2011-06-01")["n_cancelled_invoices_180d"] == 1
    assert row(df, 1, "2011-06-01")["cancelled_amount_180d"] == 4.0 + 3.0
    # The Manual line of 06-20 waits for the scoring cutoff (07-01).
    assert row(df, 1, "2011-07-01")["n_cancelled_invoices_180d"] == 2
    assert row(df, 1, "2011-07-01")["cancelled_amount_180d"] == 4.0 + 3.0 + 7.0


def test_manual_cancellations_count_as_cancellations(warehouse: Path) -> None:
    """D-027: the order cancelled by a Manual line stays in the (gross) sales, as with a
    product cancellation, and the cancellation features now show it."""
    cancelled = row(dataset(warehouse), 7, "2011-05-01")
    assert cancelled["sales_90d"] == 600.0  # the Manual sale line is not a product sale
    assert cancelled["n_invoices_90d"] == 1
    assert cancelled["n_purchase_days_180d"] == 1
    assert cancelled["n_cancelled_invoices_180d"] == 1
    assert cancelled["cancelled_amount_180d"] == 600.0
    assert cancelled["cancellation_rate_180d"] == pytest.approx(1.0)
    assert cancelled["last_country"] == "United Kingdom"


def test_manual_cancellations_are_kept_apart_and_deduplicated(warehouse: Path) -> None:
    manual = query(warehouse, "SELECT * FROM staging.stg_manual_cancellations")
    # The copy is removed, and the Manual sale line 7003 is not a cancellation.
    assert sorted(manual["invoice"]) == ["C1100", "C1200", "C3003", "C4004", "C7002"]
    stg = query(warehouse, "SELECT invoice, stock_code FROM staging.stg_transactions")
    assert "M" not in set(stg["stock_code"])
    assert not set(stg["invoice"]) & {"C3003", "C4004", "C7002", "7003"}


def test_customer_value_is_net_of_every_cancellation(warehouse: Path) -> None:
    df = dataset(warehouse)
    # Customer 3 at 04-01: 20 bought, 8 cancelled (product), 5 cancelled (Manual).
    one_timer = row(df, 3, "2011-04-01")
    assert one_timer["sales_90d"] == 20.0
    assert one_timer["net_sales_90d"] == 20.0 - 8.0 - 5.0
    # Customer 4: the Manual line of 05-25 is after the 05-01 cutoff, so not subtracted...
    assert row(df, 4, "2011-05-01")["net_sales_90d"] == 20.0
    # ...and at 06-01 it exceeds the net sales: the value is floored at 0.
    assert row(df, 4, "2011-06-01")["net_sales_90d"] == 0.0
    # Customer 7: the whole order was cancelled by a Manual line.
    assert row(df, 7, "2011-05-01")["net_sales_90d"] == 0.0
    assert (df["net_sales_90d"] >= 0).all()
    assert (df["net_sales_90d"] <= df["sales_90d"]).all()


def test_country_is_taken_at_the_cutoff(warehouse: Path) -> None:
    df = dataset(warehouse)
    assert row(df, 4, "2011-05-01")["is_uk"]  # the move to France happens on 05-20
    assert not row(df, 4, "2011-06-01")["is_uk"]


@pytest.mark.parametrize("cutoff", ["2011-04-01", "2011-05-01", "2011-06-01"])
def test_features_do_not_change_when_future_data_is_removed(
    warehouse: Path, tmp_path: Path, cutoff: str
) -> None:
    """Time-travel test: features at a cutoff, computed with all the data, must equal the
    same features computed from a warehouse that stops just before that cutoff."""
    past_rows = [r for r in raw_rows() if r["invoice_date"] < ts(cutoff)]
    truncated = build_warehouse(tmp_path / "warehouse.duckdb", past_rows)
    run_dbt(
        ["run", "--select", "+customer_features", "+customer_value"],
        warehouse=truncated,
        dbt_vars=DBT_VARS,
        work_dir=tmp_path,
    )
    for table in ("customer_features", "customer_value"):
        sql = f"""
            SELECT * FROM marts.{table}
            WHERE cutoff_date = DATE '{cutoff}' ORDER BY customer_id
        """
        full = query(warehouse, sql)
        past_only = query(truncated, sql)
        assert len(full) > 0
        pd.testing.assert_frame_equal(full, past_only)
