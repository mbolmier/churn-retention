"""SHAP explanations of the final churn model, global and per customer (decision D-019).

Contributions are on the raw score (log-odds) scale, where they add up exactly:
base value + sum of contributions = raw score. The month of the cutoff is the same for
every customer of a cutoff, so its contribution is reported apart as a season effect.

Usage:
    uv run python -m churn.explain       # needs the model saved by churn.train
"""

import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from churn import config  # noqa: E402
from churn.audit import to_markdown  # noqa: E402
from churn.modeling import (  # noqa: E402
    SEASON_FEATURE,
    ChurnModel,
    feature_matrix,
    load_dataset,
    split_frames,
)
from churn.train import MODEL_PATH  # noqa: E402

log = logging.getLogger(__name__)

REPORT_PATH = config.DOCS_DIR / "explanations.md"
FIGURES_DIR = config.DOCS_DIR / "figures"
TOP_K = 3

FEATURE_LABELS = {
    "recency_days": "days since last purchase",
    "tenure_days_capped": "days since first purchase (capped at 180)",
    "is_one_time_buyer": "single purchase day in 180 days",
    "n_purchase_days_30d": "purchase days, last 30 days",
    "n_purchase_days_90d": "purchase days, last 90 days",
    "n_purchase_days_180d": "purchase days, last 180 days",
    "n_invoices_90d": "invoices, last 90 days",
    "n_invoices_180d": "invoices, last 180 days",
    "sales_90d": "revenue, last 90 days (GBP)",
    "sales_180d": "revenue, last 180 days (GBP)",
    "avg_invoice_value_180d": "average invoice (GBP)",
    "n_distinct_products_180d": "distinct products, last 180 days",
    "n_cancelled_invoices_180d": "cancelled invoices, last 180 days",
    "cancelled_amount_180d": "cancelled amount, last 180 days (GBP)",
    "cancellation_rate_180d": "cancelled / bought, last 180 days",
    "avg_days_between_purchases": "average days between purchases",
    "overdue_ratio": "days since last purchase / usual gap",
    "is_uk": "UK customer",
    SEASON_FEATURE: "month of the cutoff (season)",
}

# Chart colors (light surface). Diverging pair: blue = lowers risk / low value,
# red = raises risk / high value, neutral gray midpoint.
SURFACE, INK, INK_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, RED, MIDPOINT, MUTED = "#2a78d6", "#e34948", "#f0efec", "#b5b4ae"


def shap_explanation(model: ChurnModel, df: pd.DataFrame) -> shap.Explanation:
    """Exact tree SHAP values of the raw score, one row per (customer, cutoff)."""
    if model.candidate.family != "lightgbm":
        raise ValueError("TreeExplainer needs the LightGBM model")
    X = feature_matrix(df, model.features)
    return shap.TreeExplainer(model.candidate.model)(X)


def global_importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Mean |contribution| per feature, and the share of positive contributions."""
    values = explanation.values
    out = pd.DataFrame(
        {
            "feature": explanation.feature_names,
            "mean_abs_contribution": np.abs(values).mean(axis=0),
            "share_raising_risk": (values > 0).mean(axis=0),
        }
    )
    out.insert(1, "label", out["feature"].map(FEATURE_LABELS))
    return out.sort_values("mean_abs_contribution", ascending=False, ignore_index=True)


def customer_explanations(
    model: ChurnModel, df: pd.DataFrame, explanation: shap.Explanation, top_k: int = TOP_K
) -> pd.DataFrame:
    """For each customer: the top_k features raising and lowering the risk (season apart).

    One row per (customer, direction, rank). ``season_effect`` is the contribution of the
    cutoff month, ``base_value`` the average raw score of the training data.
    """
    names = list(explanation.feature_names)
    season = names.index(SEASON_FEATURE) if SEASON_FEATURE in names else None
    behaviour = [i for i in range(len(names)) if i != season]
    proba = model.predict_proba(df)
    rows = []
    for i in range(len(df)):
        contrib = explanation.values[i]
        season_effect = float(contrib[season]) if season is not None else 0.0
        ordered = sorted(behaviour, key=lambda j: contrib[j])
        picks = {
            "raises risk": [j for j in reversed(ordered) if contrib[j] > 0][:top_k],
            "lowers risk": [j for j in ordered if contrib[j] < 0][:top_k],
        }
        for direction, indices in picks.items():
            for rank, j in enumerate(indices, start=1):
                rows.append(
                    {
                        "customer_id": df["customer_id"].iloc[i],
                        "cutoff_date": df["cutoff_date"].iloc[i],
                        "churn_probability": proba[i],
                        "base_value": float(explanation.base_values[i]),
                        "season_effect": season_effect,
                        "direction": direction,
                        "rank": rank,
                        "feature": names[j],
                        "label": FEATURE_LABELS[names[j]],
                        "value": float(explanation.data[i, j]),
                        "contribution": float(contrib[j]),
                    }
                )
    return pd.DataFrame(rows)


def pick_examples(df: pd.DataFrame, proba: np.ndarray) -> dict[str, int]:
    """Three illustrative customers: row positions in ``df`` (deterministic)."""
    one_time = df["is_one_time_buyer"].to_numpy(dtype=bool)
    order = np.argsort(-proba, kind="stable")
    regular_high = next(i for i in order if not one_time[i])
    one_time_high = next(i for i in order if one_time[i])
    regular_low = next(i for i in order[::-1] if not one_time[i])
    return {
        "regular customer, highest risk": int(regular_high),
        "one-time buyer, highest risk": int(one_time_high),
        "regular customer, lowest risk": int(regular_low),
    }


# --- Figures ------------------------------------------------------------------------------


def _style(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_importance(importance: pd.DataFrame, path: Path, top: int = 12) -> Path:
    shown = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(shown) + 1.2), facecolor=SURFACE)
    _style(ax)
    colors = [MUTED if f == SEASON_FEATURE else BLUE for f in shown["feature"]]
    ax.barh(shown["label"], shown["mean_abs_contribution"], color=colors, height=0.6)
    for y, (feature, value) in enumerate(
        zip(shown["feature"], shown["mean_abs_contribution"], strict=True)
    ):
        note = "  same for every customer of a cutoff" if feature == SEASON_FEATURE else ""
        ax.annotate(
            f"{value:.2f}{note}",
            (value, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK_SECONDARY,
        )
    ax.set_xlabel("Mean |SHAP contribution| (log-odds)", color=INK_SECONDARY, fontsize=10)
    ax.set_title("What drives the churn score, test cutoff", color=INK, fontsize=12, loc="left")
    ax.set_xlim(0, importance["mean_abs_contribution"].max() * 1.6)
    return _save(fig, path)


def plot_beeswarm(explanation: shap.Explanation, path: Path, top: int = 12) -> Path:
    labelled = shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=explanation.data,
        feature_names=[FEATURE_LABELS[f] for f in explanation.feature_names],
    )
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, MIDPOINT, RED])
    plt.figure(facecolor=SURFACE)
    np.random.seed(0)  # shap shuffles the points with the global generator
    shap.plots.beeswarm(labelled, max_display=top, show=False, color=cmap, plot_size=(8, 6))
    fig = plt.gcf()
    for ax in fig.axes:
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    fig.axes[0].set_xlabel(
        "SHAP contribution (log-odds): > 0 raises the churn risk",
        color=INK_SECONDARY,
        fontsize=10,
    )
    fig.axes[0].set_title(
        "Direction of each feature's effect, test cutoff", color=INK, fontsize=12, loc="left"
    )
    return _save(fig, path)


def plot_customer(explained: pd.DataFrame, title: str, path: Path) -> Path:
    """Top features raising (red) and lowering (blue) one customer's risk."""
    rows = explained.sort_values("contribution")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4), facecolor=SURFACE)
    _style(ax)
    colors = [RED if c > 0 else BLUE for c in rows["contribution"]]
    labels = [
        f"{lab} = {_fmt_value(v)}" for lab, v in zip(rows["label"], rows["value"], strict=True)
    ]
    ax.barh(labels, rows["contribution"], color=colors, height=0.6)
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    first = explained.iloc[0]
    ax.set_xlabel("SHAP contribution (log-odds)", color=INK_SECONDARY, fontsize=10)
    ax.set_title(
        f"{title}: churn probability {first['churn_probability']:.0%}"
        f" (season effect {first['season_effect']:+.2f})",
        color=INK,
        fontsize=11,
        loc="left",
    )
    return _save(fig, path)


def _fmt_value(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 10 else f"{value:.2g}"


# --- Report -------------------------------------------------------------------------------


def render_report(
    importance: pd.DataFrame,
    examples: dict[str, pd.DataFrame],
    explanation: shap.Explanation,
    cutoff: str,
) -> str:
    table = importance.assign(
        mean_abs_contribution=importance["mean_abs_contribution"].map("{:.3f}".format),
        share_raising_risk=importance["share_raising_risk"].map("{:.0%}".format),
    )
    sections = []
    for i, (title, explained) in enumerate(examples.items(), start=1):
        first = explained.iloc[0]
        shown = explained[["direction", "rank", "label", "value", "contribution"]].assign(
            value=explained["value"].map(_fmt_value),
            contribution=explained["contribution"].map("{:+.3f}".format),
        )
        sections.append(
            f"### {i}. {title.capitalize()}: customer {first['customer_id']}\n\n"
            f"Churn probability {first['churn_probability']:.1%}. Raw score = base value "
            f"{first['base_value']:+.3f} + season effect {first['season_effect']:+.3f} "
            f"+ behaviour contributions.\n\n"
            f"{to_markdown(shown)}\n\n"
            f"![Customer {i}](figures/shap_customer_{i}.png)\n"
        )
    return f"""# Model explanations (step 6, SHAP)

Generated by `uv run python -m churn.explain`. Decision: D-019 in
[decisions.md](decisions.md). Final model explained on the test cutoff ({cutoff},
{len(explanation.values):,} customers). Contributions are in log-odds of the raw score,
before Platt calibration (a monotone rescaling that changes neither their sign nor
their order). SHAP uses the features only, never the label.

## Global: what drives the score

{to_markdown(table)}

The month of the cutoff ranks high but is the same for every customer of a cutoff: it
shifts the whole cutoff, it does not rank customers. Its effect is negative here because
the 90 days after a September cutoff are the pre-Christmas peak (September to November),
when almost every active wholesaler buys again: the lowest churn of all cutoffs.
In the beeswarm, gray points are missing values: the average gap and the overdue ratio
do not exist for customers with a single purchase day.

![Importance](figures/shap_importance.png)

![Beeswarm](figures/shap_beeswarm.png)

## Per customer: the top {TOP_K} reasons each way (season apart)

{chr(10).join(sections)}"""


def run(
    model_path: Path = MODEL_PATH,
    df: pd.DataFrame | None = None,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model: ChurnModel = joblib.load(model_path)
    test = split_frames(load_dataset() if df is None else df)["test"]
    explanation = shap_explanation(model, test)
    importance = global_importance(explanation)
    explained = customer_explanations(model, test, explanation)

    examples = {}
    for i, (title, row) in enumerate(pick_examples(test, model.predict_proba(test)).items(), 1):
        customer = test["customer_id"].iloc[row]
        examples[title] = explained[explained["customer_id"] == customer]
        plot_customer(examples[title], title.capitalize(), figures_dir / f"shap_customer_{i}.png")
    plot_importance(importance, figures_dir / "shap_importance.png")
    plot_beeswarm(explanation, figures_dir / "shap_beeswarm.png")

    cutoff = str(test["cutoff_date"].iloc[0])[:10]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(importance, examples, explanation, cutoff), encoding="utf-8"
    )
    log.info("Report: %s", report_path)
    return importance, explained


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    importance, _ = run()
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
