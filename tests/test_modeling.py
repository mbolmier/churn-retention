"""Models, selection and evaluation on a synthetic churn dataset (decisions D-015 to D-018)."""

import inspect
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from churn import config, modeling, train
from churn.evaluation import (
    calibration_table,
    lift_at,
    paired_bootstrap,
    precision_at,
    threshold_metrics,
    top_k_mask,
)
from churn.modeling import (
    BEHAVIOUR_FEATURES,
    FEATURE_SETS,
    LABEL,
    NOT_FEATURES,
    PlattCalibrator,
    RFMRule,
    best_f1_threshold,
    feature_matrix,
    make_logistic,
    select_model,
    split_frames,
)

CUTOFFS = {
    "2010-06-01": "train",
    "2010-07-01": "train",
    "2010-08-01": "train",
    "2010-09-01": "train",
    "2011-06-01": "validation",
    "2011-09-01": "test",
}


def synthetic_dataset(rows_per_cutoff: int = 400, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like marts.churn_dataset; churn rises with recency, falls with frequency."""
    rng = np.random.default_rng(seed)
    frames = []
    for cutoff, split in CUTOFFS.items():
        n = rows_per_cutoff
        days_180 = rng.poisson(2.0, n) + 1
        days_90 = np.minimum(days_180, rng.poisson(1.0, n) + 1)
        days_30 = np.minimum(days_90, rng.poisson(0.5, n))
        recency = rng.integers(1, 91, n)
        sales_180 = rng.lognormal(6, 1, n) * days_180
        one_time = days_180 == 1
        gap = np.where(one_time, np.nan, rng.uniform(5, 90, n))
        logit = 0.04 * recency - 0.5 * np.log1p(days_180) - 1.0 + rng.normal(0, 0.5, n)
        frames.append(
            pd.DataFrame(
                {
                    "customer_id": np.arange(n) + 10_000,
                    "cutoff_date": pd.Timestamp(cutoff),
                    "split": split,
                    "last_purchase_day": pd.Timestamp(cutoff) - pd.to_timedelta(recency, "D"),
                    "recency_days": recency,
                    "tenure_days_capped": np.minimum(recency + rng.integers(0, 150, n), 180),
                    "is_one_time_buyer": one_time,
                    "n_purchase_days_30d": days_30,
                    "n_purchase_days_90d": days_90,
                    "n_purchase_days_180d": days_180,
                    "n_invoices_90d": days_90,
                    "n_invoices_180d": days_180,
                    "sales_90d": sales_180 * days_90 / days_180,
                    "sales_180d": sales_180,
                    "avg_invoice_value_180d": sales_180 / days_180,
                    "n_distinct_products_180d": rng.integers(1, 100, n),
                    "n_cancelled_invoices_180d": rng.poisson(0.3, n),
                    "cancelled_amount_180d": rng.exponential(10, n),
                    "cancellation_rate_180d": rng.uniform(0, 0.1, n),
                    "avg_days_between_purchases": gap,
                    "overdue_ratio": recency / gap,
                    "last_country": np.where(rng.random(n) < 0.9, "United Kingdom", "France"),
                    "is_uk": rng.random(n) < 0.9,
                    "cutoff_month": pd.Timestamp(cutoff).month,
                    LABEL: (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return synthetic_dataset()


@pytest.fixture
def small_grids(monkeypatch):
    """Two LightGBM settings and two C values: enough to exercise the selection, and fast."""
    monkeypatch.setattr(modeling, "LGBM_GRID", [{"num_leaves": 7, "min_child_samples": 20}])
    monkeypatch.setattr(modeling, "LOGISTIC_C_GRID", (0.1, 1.0))


# --- Feature allow-list (D-015) -------------------------------------------------------------


def test_allowed_features_never_include_identifiers_dates_or_label():
    for features in FEATURE_SETS.values():
        assert not set(features) & set(NOT_FEATURES)
        assert len(features) == len(set(features))
    assert "cutoff_month" not in BEHAVIOUR_FEATURES


def test_feature_matrix_refuses_forbidden_columns(dataset):
    with pytest.raises(ValueError, match="customer_id"):
        feature_matrix(dataset, ["recency_days", "customer_id"])


def test_feature_matrix_turns_booleans_into_numbers(dataset):
    X = feature_matrix(dataset, BEHAVIOUR_FEATURES)
    assert list(X.columns) == BEHAVIOUR_FEATURES
    assert set(X["is_one_time_buyer"].unique()) <= {0.0, 1.0}
    assert all(dtype.kind == "f" for dtype in X.dtypes)


def test_every_allowed_feature_is_built_by_dbt():
    sql = (config.DBT_DIR / "models" / "marts" / "customer_features.sql").read_text()
    for feature in FEATURE_SETS["behaviour+month"]:
        assert re.search(rf"\bas {feature}\b", sql), feature


# --- RFM rule and logistic preprocessing (D-016) --------------------------------------------


def test_rfm_rule_ranks_late_rare_and_small_customers_higher():
    train_rows = pd.DataFrame(
        {
            "recency_days": [5, 30, 60, 85],
            "n_purchase_days_180d": [8, 4, 2, 1],
            "sales_180d": [5000.0, 1000.0, 300.0, 50.0],
        }
    )
    rule = RFMRule().fit(train_rows)
    score = rule.score(train_rows)
    assert list(np.argsort(score)) == [0, 1, 2, 3]
    assert score.min() >= 0 and score.max() <= 1


def test_rfm_score_of_a_customer_does_not_depend_on_who_else_is_scored(dataset):
    frames = split_frames(dataset)
    rule = RFMRule().fit(frames["train"])
    test = frames["test"]
    alone = rule.score(test.iloc[[0]])
    in_batch = rule.score(test)[0]
    assert alone[0] == pytest.approx(in_batch)


def test_logistic_preprocessing_is_fitted_on_training_rows_only(dataset):
    frames = split_frames(dataset)
    features = BEHAVIOUR_FEATURES
    X_train = feature_matrix(frames["train"], features)
    pipeline = make_logistic(features, C=1.0).fit(X_train, frames["train"][LABEL])

    # The imputed value is the training median, which differs from the median of all rows:
    # a pipeline fitted on train + validation + test would fail here.
    gap = "avg_days_between_purchases"
    imputer = pipeline.named_steps["simpleimputer"]
    position = list(pipeline[0].get_feature_names_out()).index(gap)
    assert imputer.statistics_[position] == pytest.approx(X_train[gap].median())
    assert X_train[gap].median() != pytest.approx(dataset[gap].median())

    scaler = pipeline.named_steps["standardscaler"]
    prepared_train = pipeline[:-2].transform(X_train)
    np.testing.assert_allclose(scaler.mean_, np.nanmean(imputer.transform(prepared_train), 0))


# --- Calibration and threshold (D-017) ------------------------------------------------------


def test_platt_calibrator_recovers_a_known_mapping():
    rng = np.random.default_rng(1)
    raw = rng.normal(0, 2, 20_000)
    y = (rng.random(raw.size) < 1 / (1 + np.exp(-(0.5 * raw - 1.0)))).astype(int)
    calibrator = PlattCalibrator().fit(raw, y)
    assert calibrator.a == pytest.approx(0.5, abs=0.05)
    assert calibrator.b == pytest.approx(-1.0, abs=0.05)
    assert np.all(np.diff(calibrator.transform(np.sort(raw))) >= 0)


def test_best_f1_threshold_on_a_separable_example():
    y = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    assert best_f1_threshold(y, proba) == pytest.approx(0.6)


def test_selection_only_receives_train_and_validation():
    assert list(inspect.signature(select_model).parameters) == ["train", "validation"]


def test_selection_picks_the_best_validation_candidate(dataset, small_grids):
    frames = split_frames(dataset)
    selection = select_model(frames["train"], frames["validation"])
    assert len(selection.candidates) == 2 * (2 + 1)  # 2 feature sets x (2 C + 1 LightGBM)
    best = max(c.val_pr_auc for c in selection.candidates)
    assert selection.final.candidate.val_pr_auc == best
    assert 0 < selection.final.threshold < 1
    proba = selection.final.predict_proba(frames["test"])
    assert proba.min() > 0 and proba.max() < 1


# --- Metrics (D-018) -----------------------------------------------------------------------


def test_top_k_takes_the_ceiling_of_the_fraction():
    assert top_k_mask(np.arange(25), 0.10).sum() == 3
    assert list(np.flatnonzero(top_k_mask(np.arange(25), 0.10))) == [22, 23, 24]


def test_precision_and_lift_at_top_ten_percent():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 1, 0] * 2)  # 20 % churn
    score = np.arange(20)[::-1].astype(float)  # rows 0 and 1 have the highest scores
    assert precision_at(y, score) == pytest.approx(0.5)  # top 2 rows: one churner
    assert lift_at(y, score) == pytest.approx(0.5 / 0.2)


def test_threshold_metrics_count_flagged_customers():
    out = threshold_metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.2, 0.1]), 0.5)
    assert out == {"threshold": 0.5, "share_flagged": 0.5, "precision": 0.5, "recall": 0.5}


def test_calibration_table_has_equal_bins():
    rng = np.random.default_rng(0)
    proba = rng.random(1000)
    table = calibration_table((rng.random(1000) < proba).astype(int), proba)
    assert list(table["n"]) == [100] * 10
    assert table["predicted"].is_monotonic_increasing


def test_paired_bootstrap_of_a_model_against_itself_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    score = rng.random(300)
    out = paired_bootstrap(y, score, score, n_resamples=50)
    assert out == {"diff": 0.0, "low": 0.0, "high": 0.0}


# --- End to end: the test labels never influence the frozen model ------------------------


def test_run_writes_report_model_and_ignores_test_labels(dataset, small_grids, tmp_path):
    out = tmp_path / "first"
    selection, results = train.run(
        dataset,
        report_path=out / "report.md",
        figures_dir=out / "figures",
        model_path=out / "model.joblib",
        mlflow_dir=tmp_path / "mlflow",
    )
    assert (out / "report.md").read_text().startswith("# Model report")
    assert (out / "figures" / "test_calibration.png").exists()
    reloaded = joblib.load(out / "model.joblib")
    test_rows = split_frames(dataset)["test"]
    np.testing.assert_allclose(
        reloaded.predict_proba(test_rows), selection.final.predict_proba(test_rows)
    )
    assert (tmp_path / "mlflow" / "mlflow.db").exists()

    # Flip every test label: the chosen model, calibration, threshold and test scores
    # must not move, only the metrics computed against those labels.
    flipped = dataset.copy()
    is_test = flipped["split"] == "test"
    flipped.loc[is_test, LABEL] = 1 - flipped.loc[is_test, LABEL]
    out2 = tmp_path / "flipped"
    selection2, results2 = train.run(
        flipped,
        report_path=out2 / "report.md",
        figures_dir=out2 / "figures",
        model_path=out2 / "model.joblib",
        mlflow_dir=tmp_path / "mlflow",
    )
    assert selection2.final.candidate.name == selection.final.candidate.name
    assert selection2.final.threshold == selection.final.threshold
    assert selection2.final.calibrator == selection.final.calibrator
    for name, score in results.headline.items():
        np.testing.assert_allclose(results2.headline[name], score)
    assert not results2.overall["pr_auc"].equals(results.overall["pr_auc"])
