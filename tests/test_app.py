"""Batch scores, scoring API and Streamlit app (decision D-025).

They read the versioned scores file (app_data/scores.parquet): no warehouse, model or
LLM is needed, as in CI, in the Docker image and in the online demo.
"""

import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from churn import config, serving
from churn.api import app
from churn.retention import CALL_ACTIONS, CustomerFacts, Factor, template_recommendation
from churn.score import customer_record, season_reference, write_scores

APP_FILE = config.PROJECT_ROOT / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def scores():
    return serving.load_scores()


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def record(customer_id: int, gain: float, action: str = "reactivation_call") -> dict:
    return {
        "customer_id": customer_id,
        "call_gain": gain,
        "churn_probability": 0.5,
        "net_sales_90d": 100.0,
        "recommendation": {"action": action, "source": "template"},
    }


# --- Scores file ---------------------------------------------------------------------------------


def test_scores_cover_the_scoring_cutoff_in_priority_order(scores):
    rows = scores.customers
    assert scores.meta["cutoff_date"] == "2011-12-10"
    assert scores.meta["customers"] == len(rows) == len({c["customer_id"] for c in rows})
    gains = [c["call_gain"] for c in rows]
    assert gains == sorted(gains, reverse=True)


def test_every_brief_respects_the_allowed_actions(scores):
    for c in scores.customers:
        rec = c["recommendation"]
        assert rec["action"] in c["allowed_actions"]
        assert (rec["action"] in CALL_ACTIONS) == (c["call_gain"] > 0)
        assert rec["source"] in {"llm", "llm_retry", "template", "rule"}
    summary = scores.summary()
    assert sum(summary["actions"].values()) == len(scores.customers)
    assert summary["brief_sources"]["llm"] > 0  # the cached demo customers


def test_a_call_worth_a_fraction_of_a_penny_keeps_a_positive_gain():
    """The rule calls when the expected gain is > 0 (D-020): the served gain must not be
    rounded down to 0 (customer 17966 at the scoring cutoff had 0.0035 GBP, D-027)."""
    facts = CustomerFacts(
        customer_id=1,
        cutoff_date="2011-12-10",
        one_time_buyer=False,
        country="United Kingdom",
        churn_probability=0.66,
        value_90d=504.0,
        call_gain=0.0035,
        allowed=("reactivation_call",),
        raising=(Factor("recency_days", "days since last purchase", "45"),),
        lowering=(),
        season_effect=0.3,
    )
    record = customer_record(facts, template_recommendation(facts))
    assert record["recommendation"]["action"] in CALL_ACTIONS
    assert record["call_gain"] > 0


def test_served_data_never_contains_a_label(scores):
    assert all("churned" not in c for c in scores.customers)


def test_scores_round_trip_through_parquet(tmp_path):
    rows = [record(2, 10.0), record(1, 5.0, "no_action")]
    path = write_scores(rows, {"cutoff_date": "2011-12-10"}, tmp_path / "s.parquet")
    back = serving.read_scores(path)
    assert list(back.customers) == rows and back.meta["customers"] == 2
    assert [c["customer_id"] for c in back.select("no_action")] == [1]
    assert [c["customer_id"] for c in back.select(limit=1, offset=1)] == [1]


def test_a_replaced_scores_file_is_read_again(tmp_path):
    # A long-running app must serve a new release without a restart (D-025).
    path = tmp_path / "s.parquet"
    write_scores([record(1, 5.0)], {"cutoff_date": "2011-12-10"}, path)
    first = serving.load_scores(path)
    assert serving.load_scores(path) is first  # unchanged file: cached
    write_scores([record(1, 5.0), record(2, 3.0)], {"cutoff_date": "2011-12-10"}, path)
    later = path.stat().st_mtime_ns + 1_000_000_000  # coarse file clocks
    os.utime(path, ns=(later, later))
    assert [c["customer_id"] for c in serving.load_scores(path).customers] == [1, 2]


def test_season_reference_reads_the_training_cutoffs_of_the_same_month():
    import pandas as pd

    train = pd.DataFrame(
        {
            "cutoff_month": [12, 12, 6],
            "cutoff_date": pd.to_datetime(["2010-12-01", "2010-12-01", "2010-06-01"]),
            "churned": [1, 0, 1],
        }
    )
    ref = season_reference(train, 12)
    assert ref == {
        "month": 12,
        "training_cutoffs_same_month": ["2010-12-01"],
        "observed_churn_same_month": 0.5,
    }


# --- API -----------------------------------------------------------------------------------------


def test_health_and_summary(client, scores):
    health = client.get("/health").json()
    assert health == {
        "status": "ok",
        "cutoff_date": "2011-12-10",
        "customers": len(scores.customers),
    }
    assert client.get("/summary").json()["customers"] == len(scores.customers)


def test_customers_are_listed_in_priority_order_and_filtered(client):
    top = client.get("/customers", params={"limit": 5}).json()
    assert len(top) == 5
    assert [c["call_gain"] for c in top] == sorted((c["call_gain"] for c in top), reverse=True)
    emails = client.get("/customers", params={"action": "reorder_reminder_email"}).json()
    assert emails and {c["action"] for c in emails} == {"reorder_reminder_email"}
    assert client.get("/customers", params={"action": "discount"}).status_code == 422


def test_customer_detail_and_unknown_customer(client, scores):
    first = scores.customers[0]
    detail = client.get(f"/customers/{first['customer_id']}").json()
    assert detail["recommendation"]["action"] == first["recommendation"]["action"]
    assert detail["factors_raising_risk"][0]["contribution"] > 0
    assert client.get("/customers/1").status_code == 404


def test_serving_code_does_not_import_the_training_stack():
    code = (
        "import sys, churn.api, churn.serving; "
        "heavy = {'lightgbm', 'shap', 'sklearn', 'mlflow', 'dbt', 'duckdb', 'matplotlib'}; "
        "print(sorted(heavy & {m.split('.')[0] for m in sys.modules}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --- Streamlit app -------------------------------------------------------------------------------


def test_streamlit_app_shows_the_priority_list_and_a_brief(scores):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
    assert not at.exception
    assert "contact this quarter" in at.title[0].value
    first = scores.customers[0]
    assert at.selectbox[0].value == first["customer_id"]
    assert any(first["recommendation"]["headline"] in m.value for m in at.markdown)
