"""Purchase rhythm analysis used to choose the churn horizon N.

A customer is labelled churned at a cutoff date if they make no purchase in the
N days that follow. This module measures, for several candidate N:
- how long customers usually wait between two purchases,
- the churn rate it produces, and how many "churned" customers come back soon
  after the window (label noise),
- how many cutoff dates remain for time-based validation.

The purchase definition here is provisional (exploration only); dbt formalizes it
in step 4.

Usage:
    uv run python -m churn.eda
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from churn import config  # noqa: E402
from churn.audit import PRODUCT_CODE_REGEX, to_markdown  # noqa: E402

CANDIDATE_HORIZONS = (60, 90, 120, 180)
FOLLOWUP_DAYS = 90  # window after the label window used to spot false churn

# Who is scored at a cutoff: lookback in days, None meaning "the horizon N itself".
POPULATIONS = {"A: bought in the last 365 d": 365, "B: bought in the last N d": None}

# First usable cutoff: a full year of history, or six months (data starts 2009-12-01).
FIRST_CUTOFF_OPTIONS = {
    "2010-12-01 (12 months of history)": pd.Timestamp("2010-12-01"),
    "2010-06-01 (6 months of history)": pd.Timestamp("2010-06-01"),
}
COMPARISON_START = pd.Timestamp("2010-06-01")

FIGURE_PATH = config.DOCS_DIR / "figures" / "inter_purchase_gaps.png"
REPORT_PATH = config.DOCS_DIR / "purchase_rhythm.md"

# Chart colors (light surface): one series, so one hue and no legend.
SURFACE, INK, INK_SECONDARY, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6"


def purchase_days(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per (customer, day with at least one product purchase)."""
    days = con.execute(
        f"""
        SELECT DISTINCT customer_id, CAST(invoice_date AS DATE) AS day
        FROM {config.RAW_TABLE}
        WHERE regexp_matches(invoice, '^[0-9]+$')
          AND customer_id IS NOT NULL
          AND regexp_matches(stock_code, '{PRODUCT_CODE_REGEX}')
          AND quantity > 0 AND price > 0
        ORDER BY customer_id, day
        """
    ).df()
    days["day"] = pd.to_datetime(days["day"])
    return days


def inter_purchase_gaps(days: pd.DataFrame) -> pd.Series:
    """Days between two consecutive purchase days of the same customer."""
    ordered = days.sort_values(["customer_id", "day"])
    return ordered.groupby("customer_id")["day"].diff().dt.days.dropna().astype(int)


def monthly_cutoffs(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(first, last, freq="MS"))


@dataclass(frozen=True)
class CutoffBudget:
    horizon: int
    test_cutoff: pd.Timestamp
    train_cutoffs: list[pd.Timestamp]


def cutoff_budget(horizon: int, last_day: pd.Timestamp, first_cutoff: pd.Timestamp) -> CutoffBudget:
    """Monthly cutoffs available for time-based validation with horizon N.

    The test cutoff is the latest month start whose label window ends within the
    data. A train cutoff is valid only if its label window ends before the test
    cutoff, otherwise training labels would overlap the test period.
    """
    window_end_limit = last_day + pd.Timedelta(days=1)  # label window is [cutoff, cutoff + N)
    candidates = monthly_cutoffs(first_cutoff, window_end_limit - pd.Timedelta(days=horizon))
    test_cutoff = candidates[-1]
    train = [c for c in candidates if c + pd.Timedelta(days=horizon) <= test_cutoff]
    return CutoffBudget(horizon, test_cutoff, train)


def label_stats(
    days: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int,
    lookback_days: int,
    followup_days: int = FOLLOWUP_DAYS,
) -> dict:
    """Churn rate and label noise at one cutoff for one horizon."""
    before = days[days["day"] < cutoff]
    recent = before[before["day"] >= cutoff - pd.Timedelta(days=lookback_days)]
    active = set(recent["customer_id"])
    purchase_count = before[before["customer_id"].isin(active)].groupby("customer_id").size()
    one_time = set(purchase_count[purchase_count == 1].index)

    window_end = cutoff + pd.Timedelta(days=horizon)
    in_window = days[(days["day"] >= cutoff) & (days["day"] < window_end)]
    churned = active - set(in_window["customer_id"])

    followup = days[
        (days["day"] >= window_end) & (days["day"] < window_end + pd.Timedelta(days=followup_days))
    ]
    came_back = churned & set(followup["customer_id"])
    repeat = active - one_time

    def rate(part: set, whole: set) -> float:
        return len(part) / len(whole) if whole else float("nan")

    return {
        "cutoff": cutoff,
        "horizon": horizon,
        "active": len(active),
        "one_time_share": rate(one_time, active),
        "churn_rate": rate(churned, active),
        "churn_rate_one_time": rate(churned & one_time, one_time),
        "churn_rate_repeat": rate(churned & repeat, repeat),
        "false_churn_share": rate(came_back, churned),
    }


def comparison_cutoffs(days: pd.DataFrame, horizons=CANDIDATE_HORIZONS) -> list[pd.Timestamp]:
    """Same cutoffs for every N (so seasonality does not favour one horizon): month
    starts whose label window plus follow-up window fit in the data for the longest N."""
    longest = max(horizons) + FOLLOWUP_DAYS
    return monthly_cutoffs(COMPARISON_START, days["day"].max() + pd.Timedelta(days=1 - longest))


def horizon_comparison(days: pd.DataFrame, horizons=CANDIDATE_HORIZONS) -> pd.DataFrame:
    """Label statistics for each (horizon, population), averaged over the same cutoffs."""
    cutoffs = comparison_cutoffs(days, horizons)
    rows = []
    for n in horizons:
        for population, lookback in POPULATIONS.items():
            stats = pd.DataFrame(
                [label_stats(days, c, n, lookback_days=lookback or n) for c in cutoffs]
            ).mean(numeric_only=True)
            rows.append(
                {
                    "N": n,
                    "population": population,
                    "active per cutoff": round(stats.active),
                    "one-time buyers": f"{stats.one_time_share:.0%}",
                    "churn rate": f"{stats.churn_rate:.0%}",
                    "churn, one-time": f"{stats.churn_rate_one_time:.0%}",
                    "churn, repeat": f"{stats.churn_rate_repeat:.0%}",
                    "churned back within 90 d": f"{stats.false_churn_share:.0%}",
                }
            )
    return pd.DataFrame(rows)


def validation_budget(days: pd.DataFrame, horizons=CANDIDATE_HORIZONS) -> pd.DataFrame:
    """Cutoffs left for time-based validation, per horizon and first cutoff (population B)."""
    last_day = days["day"].max()
    rows = []
    for n in horizons:
        for label, first in FIRST_CUTOFF_OPTIONS.items():
            budget = cutoff_budget(n, last_day, first)
            same_season = budget.test_cutoff - pd.DateOffset(years=1) in budget.train_cutoffs
            test = label_stats(days, budget.test_cutoff, n, lookback_days=n)
            rows.append(
                {
                    "N": n,
                    "first cutoff": label,
                    "test cutoff": budget.test_cutoff.strftime("%Y-%m-%d"),
                    "train cutoffs": len(budget.train_cutoffs),
                    "train covers test season": "yes" if same_season else "no",
                    "churn rate at test cutoff": f"{test['churn_rate']:.0%}",
                }
            )
    return pd.DataFrame(rows)


def plot_gaps(gaps: pd.Series, horizons=CANDIDATE_HORIZONS, path: Path = FIGURE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    clipped = gaps[gaps <= 400]

    left.hist(clipped, bins=range(0, 410, 10), color=SERIES, edgecolor=SURFACE, linewidth=1)
    left.set_title("Days between two purchases", loc="left", color=INK, fontsize=11)
    left.set_xlabel("days", color=INK_SECONDARY)
    left.set_ylabel("number of returns", color=INK_SECONDARY)

    xs = range(0, 401)
    cdf = [(gaps <= x).mean() * 100 for x in xs]
    right.plot(xs, cdf, color=SERIES, linewidth=2)
    right.set_title("Share of returns within N days", loc="left", color=INK, fontsize=11)
    right.set_xlabel("N (days)", color=INK_SECONDARY)
    right.set_ylabel("% of returns", color=INK_SECONDARY)
    right.set_ylim(0, 100)
    for n in horizons:
        share = (gaps <= n).mean() * 100
        right.plot([n], [share], marker="o", markersize=7, color=SERIES, mec=SURFACE, mew=2)
        right.annotate(
            f"{n} d: {share:.0f}%",
            (n, share),
            textcoords="offset points",
            xytext=(8, -14),
            color=INK,
            fontsize=9,
        )

    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def render_report(days: pd.DataFrame) -> str:
    gaps = inter_purchase_gaps(days)
    percentiles = gaps.quantile([0.5, 0.75, 0.8, 0.9, 0.95]).round().astype(int)
    pct_table = pd.DataFrame(
        {"percentile": [f"p{int(q * 100)}" for q in percentiles.index], "days": percentiles}
    )
    within = pd.DataFrame(
        {
            "N (days)": list(CANDIDATE_HORIZONS),
            "returns within N": [f"{(gaps <= n).mean():.1%}" for n in CANDIDATE_HORIZONS],
        }
    )
    cutoffs = comparison_cutoffs(days)
    period = f"{cutoffs[0]:%Y-%m-%d} to {cutoffs[-1]:%Y-%m-%d}"
    plot_gaps(gaps)

    return "\n".join(
        [
            "# Purchase rhythm and churn horizon",
            "",
            "Generated by `uv run python -m churn.eda`. Purchase = sale invoice with a known "
            "customer, a product code, quantity > 0 and price > 0 (provisional rules, "
            "formalized in dbt at step 4). Gaps are measured between distinct purchase days.",
            "",
            f"{days['customer_id'].nunique():,} customers, {len(days):,} purchase days, "
            f"{len(gaps):,} returns (gaps).",
            "",
            f"![Inter-purchase gaps]({FIGURE_PATH.relative_to(config.DOCS_DIR)})",
            "",
            "## Days between two purchases",
            "",
            to_markdown(pct_table),
            "",
            to_markdown(within),
            "",
            "## Candidate horizons and populations",
            "",
            f"Averaged over the same {len(cutoffs)} monthly cutoffs for every N ({period}). "
            "Population A scores every customer who bought in the year before the cutoff; "
            "B only those who bought in the N days before it (active -> inactive). "
            "One-time buyers had a single purchase day before the cutoff. "
            "The last column is label noise: churned customers who buy again in the 90 days "
            "right after the label window. Before 2010-12-01 the 365-day lookback of A is "
            "truncated by the start of the data.",
            "",
            to_markdown(horizon_comparison(days)),
            "",
            "## Time-based validation budget (population B)",
            "",
            "Test cutoff = latest month start whose label window ends within the data. "
            "A train cutoff is kept only if its label window ends before the test cutoff "
            "(no overlap between training labels and the test period). "
            "`train covers test season` = a train cutoff exactly one year before the test one.",
            "",
            to_markdown(validation_budget(days)),
            "",
        ]
    )


def main() -> None:
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        days = purchase_days(con)
    REPORT_PATH.write_text(render_report(days), encoding="utf-8")
    print(f"Report written to {REPORT_PATH}\nFigure written to {FIGURE_PATH}")


if __name__ == "__main__":
    main()
