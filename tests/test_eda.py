import duckdb
import pandas as pd
import pytest

from churn import eda

ts = pd.Timestamp


def make_days(rows: list[tuple[int, str]]) -> pd.DataFrame:
    return pd.DataFrame({"customer_id": [c for c, _ in rows], "day": [ts(d) for _, d in rows]})


def test_purchase_days_keeps_product_sales_of_known_customers(
    con: duckdb.DuckDBPyConnection,
) -> None:
    days = eda.purchase_days(con)
    # Excluded: cancellation, POST line, rows without customer, zero-price line.
    # The duplicated LED BOX line collapses into one purchase day.
    assert list(days.itertuples(index=False, name=None)) == [
        (13085, ts("2009-12-01")),
        (17850, ts("2011-01-05")),
    ]


def test_inter_purchase_gaps_are_per_customer() -> None:
    days = make_days([(1, "2011-01-01"), (1, "2011-01-11"), (1, "2011-02-10"), (2, "2011-01-05")])
    assert eda.inter_purchase_gaps(days).tolist() == [10, 30]


@pytest.mark.parametrize(
    ("horizon", "first_cutoff", "test_cutoff", "validation_cutoff", "n_train"),
    [
        (90, "2010-12-01", "2011-09-01", "2011-06-01", 4),
        (90, "2010-06-01", "2011-09-01", "2011-06-01", 10),
        (120, "2010-06-01", "2011-08-01", "2011-04-01", 7),
        (180, "2010-12-01", "2011-06-01", "2010-12-01", 0),
    ],
)
def test_cutoff_budget(
    horizon: int, first_cutoff: str, test_cutoff: str, validation_cutoff: str, n_train: int
) -> None:
    budget = eda.cutoff_budget(horizon, ts("2011-12-09"), ts(first_cutoff))
    assert budget.test_cutoff == ts(test_cutoff)
    assert budget.validation_cutoff == ts(validation_cutoff)
    assert len(budget.train_cutoffs) == n_train


def test_cutoff_budget_label_windows_never_overlap_the_next_role() -> None:
    n = pd.Timedelta(days=90)
    budget = eda.cutoff_budget(90, ts("2011-12-09"), ts("2010-06-01"))
    for cutoff in budget.train_cutoffs:
        assert cutoff + n <= budget.validation_cutoff
    assert budget.validation_cutoff + n <= budget.test_cutoff
    # The test label window itself must end within the data (last day 2011-12-09 included).
    assert budget.test_cutoff + n <= ts("2011-12-10")


def test_cutoff_budget_allows_a_window_ending_exactly_on_the_next_cutoff() -> None:
    # 2011-06-01 + 92 days = 2011-09-01: the window [06-01, 09-01) excludes 09-01, so no overlap.
    budget = eda.cutoff_budget(92, ts("2011-12-09"), ts("2011-06-01"))
    assert budget.test_cutoff == ts("2011-09-01")
    assert budget.validation_cutoff == ts("2011-06-01")
    assert budget.train_cutoffs == []


def test_label_stats_on_a_known_scenario() -> None:
    days = make_days(
        [
            (1, "2010-12-15"),  # one purchase before the cutoff, buys again in the window
            (1, "2011-01-10"),
            (2, "2010-11-01"),  # active repeat buyer, churned, comes back after the window
            (2, "2010-12-20"),
            (2, "2011-02-05"),
            (3, "2010-12-01"),  # active one-time buyer, churned, never comes back
            (4, "2009-06-01"),  # outside the lookback: not active
            (5, "2011-01-05"),  # first purchase after the cutoff: not scored
        ]
    )
    stats = eda.label_stats(days, ts("2011-01-01"), horizon=30, lookback_days=365, followup_days=30)
    assert stats["active"] == 3
    # Only purchases before the cutoff count: customers 1 and 3 are one-time buyers.
    assert stats["one_time_share"] == pytest.approx(2 / 3)
    assert stats["churn_rate"] == pytest.approx(2 / 3)
    assert stats["churn_rate_one_time"] == 0.5
    assert stats["churn_rate_repeat"] == 1.0
    assert stats["false_churn_share"] == 0.5


def test_label_stats_never_looks_at_purchases_on_or_after_cutoff_for_activity() -> None:
    # Customer 1 only buys on the cutoff day itself: they must not count as active.
    days = make_days([(1, "2011-01-01")])
    assert eda.label_stats(days, ts("2011-01-01"), horizon=30, lookback_days=365)["active"] == 0


@pytest.mark.parametrize(
    ("purchase_day", "churned"),
    [("2011-01-30", False), ("2011-01-31", True)],  # cutoff + 29 days vs cutoff + 30 days
)
def test_label_window_excludes_its_end(purchase_day: str, churned: bool) -> None:
    days = make_days([(1, "2010-12-15"), (1, purchase_day)])
    stats = eda.label_stats(days, ts("2011-01-01"), horizon=30, lookback_days=365)
    assert stats["churn_rate"] == (1.0 if churned else 0.0)


def test_seasonality_never_reaches_a_test_label_window() -> None:
    days = make_days([(1, "2010-01-01"), (1, "2011-12-09")])
    cutoffs = pd.to_datetime(eda.seasonality(days)["cutoff"])
    # Earliest candidate test cutoff is 2011-06-01 (N = 180).
    assert (cutoffs + pd.Timedelta(days=90) <= ts("2011-06-01")).all()
