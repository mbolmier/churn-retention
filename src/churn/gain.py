"""Business gain of a retention campaign driven by the churn model (decision D-020).

Simulation on the test cutoff, with outcomes known after the fact:
- a targeted customer who would have churned is kept with probability ``success_rate``,
  which protects their value (net revenue of the 90 days before the cutoff, after every
  cancellation, a proxy for the next quarter known at the cutoff: D-021);
- every contact costs ``cost_per_contact``;
- with a discount, every targeted customer who buys gets it, including those who would
  have stayed anyway.

Net gain = margin x protected revenue - contact costs - discounts.

Usage:
    uv run python -m churn.gain       # needs the model saved by churn.train
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from churn import config  # noqa: E402
from churn.audit import to_markdown  # noqa: E402
from churn.modeling import LABEL, ChurnModel, load_dataset, split_frames  # noqa: E402
from churn.train import MODEL_PATH  # noqa: E402

log = logging.getLogger(__name__)

REPORT_PATH = config.DOCS_DIR / "gain_curve.md"
FIGURE_PATH = config.DOCS_DIR / "figures" / "gain_curve.png"
VALUE_COLUMN = "net_sales_90d"  # D-021: net of product and Manual cancellations


@dataclass(frozen=True)
class Assumptions:
    success_rate: float  # share of targeted churners kept thanks to the action
    cost_per_contact: float  # GBP per targeted customer, churner or not
    margin: float  # gross margin on protected revenue
    discount: float = 0.0  # share of the next quarter's revenue given back (option B)


# Assumptions retained as a business decision (D-020): a sales call, no discount. The central
# scenario drives the figure and the targeting rule; the two others are sensitivity.
SCENARIOS: dict[str, Assumptions] = {
    "prudent": Assumptions(success_rate=0.10, cost_per_contact=30.0, margin=0.25),
    "central": Assumptions(success_rate=0.20, cost_per_contact=20.0, margin=0.30),
    "optimistic": Assumptions(success_rate=0.30, cost_per_contact=10.0, margin=0.40),
}
MAIN_SCENARIO = "central"

# Chart colors (light surface). Fixed categorical order.
SURFACE, INK, INK_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = {
    "ranked by expected gain": "#2a78d6",
    "ranked by churn probability": "#eb6834",
    "random targeting": "#52514e",
}


def expected_gain(proba: np.ndarray, value: np.ndarray, a: Assumptions) -> np.ndarray:
    """Expected net gain of contacting each customer, from the calibrated probability."""
    proba, value = np.asarray(proba), np.asarray(value)
    kept = proba * a.success_rate * (a.margin - a.discount) * value
    windfall = (1 - proba) * a.discount * value  # discount paid to customers who stay anyway
    return kept - windfall - a.cost_per_contact


def realized_gain(y: np.ndarray, value: np.ndarray, a: Assumptions) -> pd.DataFrame:
    """Per-customer outcome of a contact, given who actually churned (y = 1)."""
    y, value = np.asarray(y), np.asarray(value)
    protected = y * a.success_rate * value
    discount = a.discount * (protected + (1 - y) * value)
    net = a.margin * protected - discount - a.cost_per_contact
    return pd.DataFrame({"protected_revenue": protected, "discount": discount, "net_gain": net})


def gain_curve(y: np.ndarray, priority: np.ndarray, value: np.ndarray, a: Assumptions):
    """Cumulative outcome when contacting customers in decreasing ``priority`` order."""
    order = np.argsort(-np.asarray(priority), kind="stable")
    outcome = realized_gain(np.asarray(y)[order], np.asarray(value)[order], a)
    n = np.arange(1, len(order) + 1)
    curve = outcome.cumsum().assign(contacted=n, share_targeted=n / len(order))
    curve["contact_cost"] = n * a.cost_per_contact
    start = pd.DataFrame([dict.fromkeys(curve.columns, 0.0)])
    return pd.concat([start, curve], ignore_index=True)


def random_curve(y: np.ndarray, value: np.ndarray, a: Assumptions, points: int = 101):
    """Expected outcome of contacting a random share of customers (a straight line)."""
    total = realized_gain(y, value, a).sum()
    share = np.linspace(0, 1, points)
    return pd.DataFrame(
        {"share_targeted": share, **{col: share * total[col] for col in total.index}}
    )


def campaign_summary(
    y: np.ndarray, proba: np.ndarray, value: np.ndarray, a: Assumptions
) -> dict[str, float]:
    """Outcome of the rule "contact if the expected gain is positive"."""
    y, proba = np.asarray(y), np.asarray(proba)
    targeted = expected_gain(proba, value, a) > 0
    per_customer = realized_gain(y[targeted], np.asarray(value)[targeted], a)
    outcome = per_customer.sum()
    best = per_customer["net_gain"].max() if targeted.any() else 0.0
    return {
        "contacted": int(targeted.sum()),
        "share_targeted": float(targeted.mean()),
        "predicted_churn": float(proba[targeted].mean()) if targeted.any() else float("nan"),
        "observed_churn": float(y[targeted].mean()) if targeted.any() else float("nan"),
        "churners_reached": int(y[targeted].sum()),
        "share_of_churners_reached": float(y[targeted].sum() / y.sum()),
        "protected_revenue": float(outcome["protected_revenue"]),
        "contact_cost": float(targeted.sum() * a.cost_per_contact),
        "discount": float(outcome["discount"]),
        "net_gain": float(outcome["net_gain"]),
        # How much the result rests on a single customer.
        "net_gain_without_best_customer": float(outcome["net_gain"] - max(best, 0.0)),
    }


# --- Figure and report --------------------------------------------------------------------


def plot_gain(curves: dict[str, pd.DataFrame], rule_point: dict, path: Path) -> Path:
    """Two panels on separate axes: protected revenue, then net gain."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=SURFACE)
    panels = (
        ("protected_revenue", "Protected revenue (GBP)"),
        ("net_gain", "Net gain after costs (GBP)"),
    )
    for ax, (column, title) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        for name, curve in curves.items():
            style = "--" if name == "random targeting" else "-"
            ax.plot(
                curve["share_targeted"] * 100,
                curve[column],
                color=SERIES[name],
                linewidth=2 if style == "-" else 1.2,
                linestyle=style,
                label=name,
            )
        ax.scatter(
            [rule_point["share_targeted"] * 100],
            [rule_point[column]],
            s=60,
            color=SERIES["ranked by expected gain"],
            edgecolor=SURFACE,
            linewidth=2,
            zorder=4,
        )
        ax.annotate(
            "rule: expected gain > 0",
            (rule_point["share_targeted"] * 100, rule_point[column]),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=9,
            color=INK,
        )
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Customers contacted (% of active customers)", color=INK_SECONDARY)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def at_shares(curve: pd.DataFrame, shares=(0.05, 0.10, 0.20, 0.30, 0.50, 1.0)) -> pd.DataFrame:
    n = curve["contacted"].max()
    rows = curve.set_index("contacted").loc[[int(np.ceil(s * n)) for s in shares]]
    return rows.reset_index()[
        ["share_targeted", "contacted", "protected_revenue", "contact_cost", "discount", "net_gain"]
    ]


def _money(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    money = ("protected_revenue", "contact_cost", "discount", "net_gain")
    for col in (*money, "net_gain_without_best_customer"):
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:,.0f}")
    if "share_targeted" in out:
        out["share_targeted"] = out["share_targeted"].map("{:.0%}".format)
    for col in ("share_of_churners_reached", "predicted_churn", "observed_churn"):
        if col in out:
            out[col] = out[col].map("{:.0%}".format)
    return out


def render_report(
    test: pd.DataFrame,
    main_curve: pd.DataFrame,
    by_probability: pd.DataFrame,
    summaries: pd.DataFrame,
) -> str:
    a = SCENARIOS[MAIN_SCENARIO]
    hypotheses = pd.DataFrame(
        [{"scenario": name, **asdict(s)} for name, s in SCENARIOS.items()]
    ).assign(
        success_rate=lambda d: d["success_rate"].map("{:.0%}".format),
        margin=lambda d: d["margin"].map("{:.0%}".format),
        discount=lambda d: d["discount"].map("{:.0%}".format),
        cost_per_contact=lambda d: d["cost_per_contact"].map("{:.0f} GBP".format),
    )
    value = test[VALUE_COLUMN]
    return f"""# Business gain curve (step 6)

Generated by `uv run python -m churn.gain`. Decision: D-020 in [decisions.md](decisions.md).
Simulation on the test cutoff ({str(test["cutoff_date"].iloc[0])[:10]}, {len(test):,} active
customers, {test[LABEL].mean():.0%} churn), with the frozen final model.

## Hypotheses (business decision)

{to_markdown(hypotheses)}

- **Value of a kept customer** (D-021): their net revenue over the 90 days before the
  cutoff, after product cancellations and Manual cancellation lines, used as a proxy for
  the next quarter (median {value.median():,.0f} GBP, total {value.sum():,.0f} GBP over all
  test customers). A first version used gross revenue: one order of 38,970 GBP cancelled
  the same day by a Manual line then made most of the gain. The fix was found while
  looking at the test, so the gain became a second look at it. Since D-027, Manual
  cancellations also count in the model features and the model was retrained: these
  numbers are a third look. Both rules are general, applied the same way to every cutoff.
- **Protected revenue** = success rate x value, summed over the targeted customers who did
  churn. **Net gain** = margin x protected revenue - contacts x cost - discounts.
- **Targeting rule**: contact a customer when p x success rate x (margin - discount) x value
  - (1 - p) x discount x value > cost, with p the calibrated churn probability. The rule
  comes from the hypotheses, it is not tuned on the test.
- The success rate is an assumption, not a measurement: only a campaign with a control
  group would measure it.

## Central scenario

![Gain curve](figures/gain_curve.png)

Targeting by expected gain (probability x value), at a few campaign sizes:

{to_markdown(_money(at_shares(main_curve)))}

Targeting by churn probability alone, same sizes:

{to_markdown(_money(at_shares(by_probability)))}

## The rule "expected gain > 0", per scenario

{to_markdown(_money(summaries))}

- `predicted_churn` vs `observed_churn`: mean calibrated probability and actual churn
  rate among the contacted customers (calibration where it matters).
- `net_gain_without_best_customer`: the same campaign without its single most profitable
  customer. Revenue is concentrated (a few wholesalers buy thousands of GBP a quarter), so
  a handful of kept customers can make most of the gain: read the net gain as an order of
  magnitude, not a forecast.
- The rule also calls the largest accounts even at a low churn probability: a 20 GBP call
  is worth it when the account is worth tens of thousands.

Central scenario: cost {a.cost_per_contact:.0f} GBP per contact, success
{a.success_rate:.0%}, margin {a.margin:.0%}, discount {a.discount:.0%}.
"""


def run(
    model_path: Path = MODEL_PATH,
    df: pd.DataFrame | None = None,
    report_path: Path = REPORT_PATH,
    figure_path: Path = FIGURE_PATH,
) -> pd.DataFrame:
    if not SCENARIOS:
        raise RuntimeError("SCENARIOS is empty: the business hypotheses are not set (D-020)")
    model: ChurnModel = joblib.load(model_path)
    test = split_frames(load_dataset() if df is None else df)["test"]
    y = test[LABEL].to_numpy()
    value = test[VALUE_COLUMN].to_numpy()
    proba = model.predict_proba(test)

    a = SCENARIOS[MAIN_SCENARIO]
    main_curve = gain_curve(y, expected_gain(proba, value, a), value, a)
    by_probability = gain_curve(y, proba, value, a)
    summaries = pd.DataFrame(
        [
            {"scenario": name, **campaign_summary(y, proba, value, s)}
            for name, s in SCENARIOS.items()
        ]
    )
    rule = summaries.set_index("scenario").loc[MAIN_SCENARIO]
    plot_gain(
        {
            "ranked by expected gain": main_curve,
            "ranked by churn probability": by_probability,
            "random targeting": random_curve(y, value, a),
        },
        rule.to_dict(),
        figure_path,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(test, main_curve, by_probability, summaries), encoding="utf-8"
    )
    log.info("Report: %s", report_path)
    return summaries


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run().to_string(index=False))


if __name__ == "__main__":
    main()
