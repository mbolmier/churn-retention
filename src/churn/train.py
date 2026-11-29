"""Train, select and evaluate the churn models; track everything in MLflow (D-015 to D-018).

Order of operations, which is the leakage guarantee:
1. ``select_model(train, validation)``: fitting, early stopping, model choice, calibration
   and threshold. The test cutoff is not passed in.
2. ``evaluate(selection, validation, test)``: the frozen models score the test cutoff.

Usage:
    uv run python -m churn.train          # report in docs/, model in data/models/
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from churn import config  # noqa: E402
from churn.audit import to_markdown  # noqa: E402
from churn.evaluation import (  # noqa: E402
    calibration_metrics,
    calibration_table,
    paired_bootstrap,
    precision_at,
    ranking_metrics,
    segment_metrics,
    threshold_metrics,
)
from churn.modeling import (  # noqa: E402
    FEATURE_SETS,
    LABEL,
    SEGMENT,
    Candidate,
    Selection,
    feature_matrix,
    load_dataset,
    select_model,
    split_frames,
)

log = logging.getLogger(__name__)

EXPERIMENT = "churn-retention"
MODEL_PATH = config.DATA_DIR / "models" / "churn_model.joblib"
REPORT_PATH = config.DOCS_DIR / "model_report.md"
FIGURES_DIR = config.DOCS_DIR / "figures"
MLFLOW_DIR = config.PROJECT_ROOT  # mlflow.db and mlruns/, both in .gitignore
SEGMENT_LABELS = {True: "one purchase day in 180 d", False: "regular (2+ purchase days)"}
FAMILY_NAMES = {"lightgbm": "LightGBM", "logistic": "Logistic regression"}
FINAL, LOGISTIC, RFM = "final model", "best logistic regression", "RFM rule"

# Chart colors (light surface). Fixed categorical order: final model, logistic, RFM rule.
SURFACE, INK, INK_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES_COLORS = {FINAL: "#2a78d6", LOGISTIC: "#eb6834", RFM: "#1baf7a"}


@dataclass
class TestResults:
    headline: dict[str, np.ndarray]  # final model, best logistic, RFM rule: test scores
    overall: pd.DataFrame
    differences: pd.DataFrame
    segments: pd.DataFrame
    calibration: pd.DataFrame
    calibration_summary: dict[str, float]
    at_threshold: dict[str, float]
    levels: pd.DataFrame  # mean predicted vs observed churn, validation and test


def _proba(candidate: Candidate, df: pd.DataFrame) -> np.ndarray:
    return candidate.model.predict_proba(feature_matrix(df, candidate.features))[:, 1]


def _label(candidate: Candidate) -> str:
    return f"{FAMILY_NAMES[candidate.family]} [{candidate.feature_set}]"


def best_per_family_and_features(selection: Selection) -> list[Candidate]:
    """Best validation candidate for each (family, feature set): the with/without month view."""
    best = {}
    for c in selection.candidates:
        key = (c.family, c.feature_set)
        if key not in best or c.val_pr_auc > best[key].val_pr_auc:
            best[key] = c
    return [best[(f, s)] for f in FAMILY_NAMES for s in FEATURE_SETS if (f, s) in best]


def evaluate(selection: Selection, validation: pd.DataFrame, test: pd.DataFrame) -> TestResults:
    """Score the test cutoff with frozen models. Nothing here is fitted."""
    y = test[LABEL].to_numpy()
    final = selection.final
    final_proba = final.predict_proba(test)
    headline = {
        FINAL: final_proba,
        LOGISTIC: _proba(selection.best_logistic, test),
        RFM: selection.rfm.score(test),
    }

    rows = []
    for c in best_per_family_and_features(selection):
        is_final = c is final.candidate
        proba = final_proba if is_final else _proba(c, test)
        rows.append(
            {
                "model": _label(c) + (" - final, calibrated" if is_final else ""),
                **ranking_metrics(y, proba),
                "brier": calibration_metrics(y, proba)["brier"],
            }
        )
    rows.append({"model": RFM, **ranking_metrics(y, headline[RFM])})

    differences = pd.DataFrame(
        [
            {
                "comparison": f"{FINAL} - {other}",
                "metric": name,
                **paired_bootstrap(y, headline[FINAL], headline[other], metric),
            }
            for other in (LOGISTIC, RFM)
            for name, metric in (
                ("pr_auc", average_precision_score),
                ("precision_top10", precision_at),
            )
        ]
    )

    segments = pd.concat(
        [
            segment_metrics(y, score, test[SEGMENT].to_numpy(), SEGMENT_LABELS).assign(model=name)
            for name, score in headline.items()
        ],
        ignore_index=True,
    )
    levels = pd.DataFrame(
        [
            {
                "split": name,
                "cutoff": str(frame["cutoff_date"].iloc[0])[:10],
                **calibration_metrics(frame[LABEL], final.predict_proba(frame)),
            }
            for name, frame in (("validation", validation), ("test", test))
        ]
    )
    return TestResults(
        headline=headline,
        overall=pd.DataFrame(rows),
        differences=differences,
        segments=segments[["model", *[c for c in segments.columns if c != "model"]]],
        calibration=calibration_table(y, final_proba),
        calibration_summary=calibration_metrics(y, final_proba),
        at_threshold=threshold_metrics(y, final_proba, final.threshold),
        levels=levels,
    )


# --- Figures ------------------------------------------------------------------------------


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_precision_recall(y: np.ndarray, headline: dict[str, np.ndarray], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    _style(ax)
    for name, color in SERIES_COLORS.items():
        precision, recall, _ = precision_recall_curve(y, headline[name])
        ax.plot(recall, precision, color=color, linewidth=2, label=name)
    ax.axhline(y.mean(), color=INK_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate(
        f"churn rate {y.mean():.0%} (random pick)",
        (0.99, y.mean()),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color=INK_SECONDARY,
    )
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set_xlabel("Recall (share of churners found)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Precision (share of flagged who churn)", color=INK_SECONDARY, fontsize=10)
    ax.set_title(
        "Precision-recall on the test cutoff (2011-09-01)", color=INK, fontsize=12, loc="left"
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _save(fig, path)


def plot_calibration(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 5), facecolor=SURFACE)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate("perfect calibration", (0.62, 0.66), rotation=45, fontsize=9, color=INK_SECONDARY)
    color = SERIES_COLORS[FINAL]
    ax.plot(table["predicted"], table["observed"], color=color, linewidth=2)
    ax.scatter(
        table["predicted"], table["observed"], s=40, color=color, edgecolor=SURFACE, zorder=3
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("Mean predicted churn probability (decile)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Observed churn rate", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Calibration of the final model, test cutoff", color=INK, fontsize=12, loc="left")
    return _save(fig, path)


# --- Report -------------------------------------------------------------------------------


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype.kind == "f":
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return out


def candidates_table(selection: Selection) -> pd.DataFrame:
    rows = [
        {
            "family": c.family,
            "features": c.feature_set,
            "params": ", ".join(f"{k}={v}" for k, v in c.params.items()),
            "trees": "" if c.n_trees is None else c.n_trees,
            "val_pr_auc": c.val_pr_auc,
            "val_log_loss": c.val_log_loss,
        }
        for c in selection.candidates
    ]
    return pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)


def render_report(
    selection: Selection, frames: dict[str, pd.DataFrame], results: TestResults
) -> str:
    final = selection.final
    validation = frames["validation"]
    rfm_val = ranking_metrics(validation[LABEL], selection.rfm.score(validation))
    sizes = pd.DataFrame(
        [
            {
                "split": name,
                "cutoffs": frame["cutoff_date"].nunique(),
                "first": str(frame["cutoff_date"].min())[:10],
                "last": str(frame["cutoff_date"].max())[:10],
                "rows": len(frame),
                "churn_rate": frame[LABEL].mean(),
            }
            for name, frame in frames.items()
        ]
    )
    cal, thr = results.calibration_summary, results.at_threshold
    return f"""# Model report (step 5)

Generated by `uv run python -m churn.train`. Decisions: D-015 to D-018 in
[decisions.md](decisions.md). Every number on the test cutoff comes from models frozen on
train and validation, and nothing was chosen on the test. Rerunning the command rebuilds
the same models (fixed seeds) and the same numbers; it does not tune anything.

The models were retrained after Manual cancellation lines joined the cancellation features
(D-027). This run is the third read of the test cutoff, declared before it ran; the
earlier test numbers stay in the decision log.

## Data

{to_markdown(_fmt(sizes))}

## Selection on the validation cutoff

Final model: **{final.candidate.name}**, {final.candidate.n_trees or "-"} trees.
Platt calibration on validation: a = {final.calibrator.a:.3f}, b = {final.calibrator.b:.3f}.
F1 threshold on validation: {final.threshold:.3f}.
RFM rule on validation: PR-AUC {rfm_val["pr_auc"]:.3f}.

{to_markdown(_fmt(candidates_table(selection)))}

Validation scores are optimistic: the same cutoff drove early stopping, the choice and
the calibration.

## Test cutoff (2011-09-01)

One row per model family and feature set (best validation candidate of each), so the
effect of `cutoff_month` is visible. Only the final model was chosen, on validation; the
other rows must not be used to switch model after the fact (that would tune on the test).
Ranking metrics do not depend on calibration. Brier: calibrated probabilities for the
final model, raw probabilities otherwise. The RFM rule gives a rank, not a probability.

{to_markdown(_fmt(results.overall))}

![Precision-recall](figures/test_precision_recall.png)

### Are the gaps real? Paired bootstrap on the test customers

Difference between two models on the same 1,000 resamples of the test customers,
with a 95 % interval. An interval that contains 0 means the test cannot separate them.

{to_markdown(_fmt(results.differences))}

### By segment (top 10 % taken inside each segment)

{to_markdown(_fmt(results.segments))}

### Calibration of the final model

Brier {cal["brier"]:.3f}; mean predicted {cal["mean_predicted"]:.3f} vs observed
{cal["observed_rate"]:.3f}.

{to_markdown(_fmt(results.calibration))}

![Calibration](figures/test_calibration.png)

Mean predicted vs observed churn per cutoff (the churn level moves with the season):

{to_markdown(_fmt(results.levels))}

### Fixed threshold from validation

At p >= {thr["threshold"]:.3f}: {thr["share_flagged"]:.1%} of test customers flagged,
precision {thr["precision"]:.3f}, recall {thr["recall"]:.3f}. The business threshold
comes in step 6, from the cost of an action and its success rate.
"""


# --- MLflow -------------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _setup_mlflow(mlflow_dir: Path) -> None:
    """Local tracking store: runs in ``mlflow.db``, artifacts in ``mlruns/`` (both untracked)."""
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_dir / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(mlflow_dir / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def _log_candidates(selection: Selection, rfm_val_pr_auc: float) -> None:
    for c in selection.candidates:
        with mlflow.start_run(run_name=c.name, nested=True):
            mlflow.log_params({"family": c.family, "feature_set": c.feature_set, **c.params})
            if c.n_trees is not None:
                mlflow.log_param("n_trees", c.n_trees)
            mlflow.log_metrics({"val_pr_auc": c.val_pr_auc, "val_log_loss": c.val_log_loss})
    with mlflow.start_run(run_name=RFM, nested=True):
        mlflow.log_params({"family": "rfm_rule", "feature_set": "recency, frequency, monetary"})
        mlflow.log_metric("val_pr_auc", rfm_val_pr_auc)


def _log_test_metrics(results: TestResults) -> None:
    for _, row in results.overall.iterrows():
        prefix = "test_" + _slug(row["model"])
        for metric in ("pr_auc", "roc_auc", "precision_top10", "lift_top10", "brier"):
            if pd.notna(row.get(metric)):
                mlflow.log_metric(f"{prefix}_{metric}", float(row[metric]))
    mlflow.log_metrics({f"test_final_{k}": v for k, v in results.calibration_summary.items()})
    for _, row in results.segments[results.segments["model"] == FINAL].iterrows():
        segment = _slug(row["segment"])
        mlflow.log_metric(f"test_final_{segment}_pr_auc", row["pr_auc"])
        mlflow.log_metric(f"test_final_{segment}_precision_top10", row["precision_top10"])


# --- Entry point --------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
    model_path: Path = MODEL_PATH,
    mlflow_dir: Path = MLFLOW_DIR,
) -> tuple[Selection, TestResults]:
    frames = split_frames(df)
    frames.pop("score", None)
    _setup_mlflow(mlflow_dir)

    with mlflow.start_run(run_name="step-05 selection and test"):
        selection = select_model(frames["train"], frames["validation"])
        validation = frames["validation"]
        rfm_val = ranking_metrics(validation[LABEL], selection.rfm.score(validation))
        _log_candidates(selection, rfm_val["pr_auc"])

        final = selection.final
        mlflow.log_params(
            {
                "final_model": final.candidate.name,
                "features": ",".join(final.features),
                "calibration_a": round(final.calibrator.a, 4),
                "calibration_b": round(final.calibrator.b, 4),
                "threshold": final.threshold,
                "train_cutoffs": frames["train"]["cutoff_date"].nunique(),
                "validation_cutoff": str(validation["cutoff_date"].iloc[0])[:10],
                "test_cutoff": str(frames["test"]["cutoff_date"].iloc[0])[:10],
            }
        )

        # The test cutoff is first read here, after everything above is frozen.
        results = evaluate(selection, validation, frames["test"])
        _log_test_metrics(results)

        y_test = frames["test"][LABEL].to_numpy()
        figures = [
            plot_precision_recall(
                y_test, results.headline, figures_dir / "test_precision_recall.png"
            ),
            plot_calibration(results.calibration, figures_dir / "test_calibration.png"),
        ]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(selection, frames, results), encoding="utf-8")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, model_path)

        for artifact in (*figures, report_path, model_path):
            mlflow.log_artifact(str(artifact))

    log.info("Final model: %s", final.candidate.name)
    log.info("Report: %s | model: %s", report_path, model_path)
    return selection, results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _, results = run(load_dataset())
    print(results.overall.to_string(index=False))
    print(results.differences.to_string(index=False))


if __name__ == "__main__":
    main()
