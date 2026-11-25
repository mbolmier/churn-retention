"""SHAP explanations (D-019) and the business gain simulation (D-020)."""

import numpy as np
import pandas as pd
import pytest
from test_modeling import synthetic_dataset

from churn import explain
from churn.gain import (
    Assumptions,
    campaign_summary,
    expected_gain,
    gain_curve,
    random_curve,
    realized_gain,
)
from churn.modeling import (
    FEATURE_SETS,
    LABEL,
    SEASON_FEATURE,
    Candidate,
    ChurnModel,
    PlattCalibrator,
    feature_matrix,
    fit_lightgbm,
    raw_score,
    split_frames,
)


@pytest.fixture(scope="module")
def fitted():
    """A LightGBM with the month, calibrated on validation, and the test rows."""
    frames = split_frames(synthetic_dataset())
    features = FEATURE_SETS["behaviour+month"]
    X_train, X_val = (feature_matrix(frames[s], features) for s in ("train", "validation"))
    model = fit_lightgbm(
        X_train,
        frames["train"][LABEL],
        X_val,
        frames["validation"][LABEL],
        {"num_leaves": 7, "min_child_samples": 20},
    )
    candidate = Candidate("lightgbm", "behaviour+month", {}, model, 0.0, 0.0, 1)
    calibrator = PlattCalibrator().fit(raw_score(model, X_val), frames["validation"][LABEL])
    return ChurnModel(candidate, calibrator, 0.5), frames["test"]


# --- SHAP (D-019) ----------------------------------------------------------------------------


def test_shap_contributions_add_up_to_the_raw_score(fitted):
    model, test = fitted
    explanation = explain.shap_explanation(model, test)
    raw = raw_score(model.candidate.model, feature_matrix(test, model.features))
    np.testing.assert_allclose(explanation.values.sum(1) + explanation.base_values, raw, atol=1e-6)


def test_every_feature_has_a_readable_label():
    assert set(FEATURE_SETS["behaviour+month"]) <= set(explain.FEATURE_LABELS)


def test_global_importance_is_sorted_and_complete(fitted):
    model, test = fitted
    importance = explain.global_importance(explain.shap_explanation(model, test))
    assert list(importance["feature"]).count(SEASON_FEATURE) == 1
    assert len(importance) == len(model.features)
    assert importance["mean_abs_contribution"].is_monotonic_decreasing


def test_customer_explanations_keep_the_season_apart(fitted):
    model, test = fitted
    explanation = explain.shap_explanation(model, test)
    explained = explain.customer_explanations(model, test, explanation, top_k=3)
    assert SEASON_FEATURE not in set(explained["feature"])
    month = model.features.index(SEASON_FEATURE)
    first = explained[explained["customer_id"] == test["customer_id"].iloc[0]]
    assert first["season_effect"].iloc[0] == pytest.approx(explanation.values[0, month])

    per_side = explained.groupby(["customer_id", "direction"]).size()
    assert per_side.max() <= 3
    raises = explained[explained["direction"] == "raises risk"]
    lowers = explained[explained["direction"] == "lowers risk"]
    assert (raises["contribution"] > 0).all() and (lowers["contribution"] < 0).all()
    # Rank 1 is the strongest push in its direction.
    for _, group in raises.groupby("customer_id"):
        assert group.sort_values("rank")["contribution"].is_monotonic_decreasing


def test_examples_are_deterministic_and_match_their_description(fitted):
    model, test = fitted
    proba = model.predict_proba(test)
    picks = explain.pick_examples(test, proba)
    assert picks == explain.pick_examples(test, proba)
    one_time = test["is_one_time_buyer"].to_numpy()
    assert one_time[picks["one-time buyer, highest risk"]]
    regular_high = picks["regular customer, highest risk"]
    assert not one_time[regular_high]
    assert proba[regular_high] == proba[~one_time].max()


# --- Gain simulation (D-020) -----------------------------------------------------------------

CALL_ONLY = Assumptions(success_rate=0.2, cost_per_contact=20.0, margin=0.3)
WITH_DISCOUNT = Assumptions(success_rate=0.2, cost_per_contact=20.0, margin=0.3, discount=0.05)


def test_realized_gain_by_hand():
    y = np.array([1, 0])
    value = np.array([1000.0, 500.0])
    out = realized_gain(y, value, CALL_ONLY)
    # Churner: 20 % x 1,000 protected, 30 % margin = 60, minus 20 of cost.
    assert list(out["protected_revenue"]) == [200.0, 0.0]
    assert list(out["net_gain"]) == pytest.approx([40.0, -20.0])

    out = realized_gain(y, value, WITH_DISCOUNT)
    # Discount: 5 % of the protected 200 for the churner, 5 % of 500 for the loyal one.
    assert list(out["discount"]) == pytest.approx([10.0, 25.0])
    assert list(out["net_gain"]) == pytest.approx([30.0, -45.0])


def test_expected_gain_is_the_mean_of_the_realized_gain():
    value = np.array([800.0])
    for a in (CALL_ONLY, WITH_DISCOUNT):
        p = 0.4
        churn = realized_gain(np.array([1]), value, a)["net_gain"].iloc[0]
        stay = realized_gain(np.array([0]), value, a)["net_gain"].iloc[0]
        assert expected_gain(np.array([p]), value, a)[0] == pytest.approx(
            p * churn + (1 - p) * stay
        )


def test_gain_curve_ends_at_the_total_and_starts_at_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    value = rng.lognormal(6, 1, 200)
    curve = gain_curve(y, rng.random(200), value, CALL_ONLY)
    total = realized_gain(y, value, CALL_ONLY).sum()
    assert curve.iloc[0][["protected_revenue", "net_gain", "contacted"]].tolist() == [0, 0, 0]
    assert curve.iloc[-1]["net_gain"] == pytest.approx(total["net_gain"])
    assert curve.iloc[-1]["share_targeted"] == 1.0
    random = random_curve(y, value, CALL_ONLY)
    assert random.iloc[-1]["net_gain"] == pytest.approx(total["net_gain"])


def test_perfect_ranking_protects_revenue_fastest():
    y = np.array([1, 1, 0, 0])
    value = np.full(4, 100.0)
    perfect = gain_curve(y, y.astype(float), value, CALL_ONLY)
    worst = gain_curve(y, 1 - y.astype(float), value, CALL_ONLY)
    assert perfect.loc[2, "protected_revenue"] == 40.0
    assert worst.loc[2, "protected_revenue"] == 0.0


def test_campaign_contacts_only_customers_with_a_positive_expected_gain():
    y = np.array([1, 0, 1])
    proba = np.array([0.9, 0.9, 0.05])
    value = np.array([1000.0, 1000.0, 1000.0])
    out = campaign_summary(y, proba, value, CALL_ONLY)
    # 0.9 x 0.2 x 0.3 x 1,000 = 54 > 20 for the first two; 0.05 x 60 = 3 < 20 for the last.
    assert out["contacted"] == 2
    assert out["churners_reached"] == 1
    assert out["share_of_churners_reached"] == 0.5
    assert out["net_gain"] == pytest.approx(60 - 20 - 20)
    assert out["net_gain_without_best_customer"] == pytest.approx(-20)  # the churner made it
    assert out["predicted_churn"] == pytest.approx(0.9)
    assert out["observed_churn"] == pytest.approx(0.5)


def test_empty_campaign_is_zero():
    out = campaign_summary(
        np.array([1, 0]), np.array([0.0, 0.0]), np.array([10.0, 10.0]), CALL_ONLY
    )
    assert out["contacted"] == 0 and out["net_gain"] == 0.0


def test_gain_report_refuses_to_run_without_hypotheses(monkeypatch):
    from churn import gain

    monkeypatch.setattr(gain, "SCENARIOS", {})
    with pytest.raises(RuntimeError, match="hypotheses"):
        gain.run(df=pd.DataFrame())


def test_targeting_does_not_depend_on_the_labels():
    """Who is called, and in which order, comes from p and value only; y only scores it."""
    rng = np.random.default_rng(3)
    proba, value = rng.random(500), rng.lognormal(6, 1, 500)
    y = (rng.random(500) < proba).astype(int)
    shuffled = rng.permutation(y)
    a = CALL_ONLY
    for labels in (y, shuffled, 1 - y):
        out = campaign_summary(labels, proba, value, a)
        assert out["contacted"] == int((expected_gain(proba, value, a) > 0).sum())
        assert out["contact_cost"] == out["contacted"] * a.cost_per_contact
    curve, curve_shuffled = (
        gain_curve(labels, expected_gain(proba, value, a), value, a) for labels in (y, shuffled)
    )
    assert curve["contacted"].equals(curve_shuffled["contacted"])
    assert curve["contact_cost"].equals(curve_shuffled["contact_cost"])
    assert not curve["protected_revenue"].equals(curve_shuffled["protected_revenue"])
