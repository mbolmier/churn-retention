"""Batch scoring of the scoring cutoff, read by the API and the app (decision D-025).

Runs the frozen model on the unlabelled scoring cutoff (2011-12-10) and adds, for each
customer, the SHAP factors, the actions the gain rule allows and the retention brief: the
LLM answer from the versioned cache, or the template for customers the cache does not
cover. This module never calls the LLM. Output: a Parquet file, one row per customer,
highest expected gain of a call first, with the run's metadata in the schema.

Usage:
    uv run python -m churn.score        # needs the model (churn.train) and the warehouse
"""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from churn import config
from churn.gain import MAIN_SCENARIO, SCENARIOS
from churn.llm import DEFAULT_MODEL, CachedClient, ResponseCache
from churn.modeling import LABEL, SEASON_FEATURE, load_dataset, load_split
from churn.retention import (
    PROMPT_VERSION,
    CustomerFacts,
    Recommendation,
    build_facts,
    recommend_many,
)
from churn.serving import META_KEY, SCORES_PATH, read_scores
from churn.train import MODEL_PATH

log = logging.getLogger(__name__)

SCORE_SPLIT = "score"


def customer_record(facts: CustomerFacts, rec: Recommendation) -> dict:
    brief = {k: v for k, v in rec.to_dict().items() if k not in ("customer_id", "cutoff_date")}
    return {
        "customer_id": facts.customer_id,
        "cutoff_date": facts.cutoff_date,
        "country": facts.country,
        "segment": "new customer" if facts.one_time_buyer else "regular customer",
        "churn_probability": round(facts.churn_probability, 4),
        "net_sales_90d": round(facts.value_90d, 2),
        # Not rounded: a call is allowed when the gain is > 0 (D-020), and rounding to pence
        # turned a gain of 0.0035 GBP into 0 (D-027).
        "call_gain": facts.call_gain,
        "allowed_actions": list(facts.allowed),
        "factors_raising_risk": [vars(f) for f in facts.raising],
        "factors_lowering_risk": [vars(f) for f in facts.lowering],
        "season_effect": round(facts.season_effect, 4),
        "recommendation": brief,
    }


def build_records(model, df: pd.DataFrame, client) -> list[dict]:
    facts = build_facts(model, df)
    recs = recommend_many(facts, client)
    records = [customer_record(f, r) for f, r in zip(facts, recs, strict=True)]
    return sorted(records, key=lambda c: (-c["call_gain"], c["customer_id"]))


def season_reference(train: pd.DataFrame, month: int) -> dict:
    """Observed churn of the training cutoffs in the same month (the model saw only those)."""
    same = train[train[SEASON_FEATURE] == month]
    return {
        "month": month,
        "training_cutoffs_same_month": sorted(str(d)[:10] for d in same["cutoff_date"].unique()),
        "observed_churn_same_month": round(float(same[LABEL].mean()), 4) if len(same) else None,
    }


def write_scores(records: list[dict], meta: dict, path: Path = SCORES_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({**meta, "customers": len(records)}, sort_keys=True)
    table = pa.Table.from_pylist(records).replace_schema_metadata({META_KEY: meta})
    pq.write_table(table, path, compression="zstd")
    return path


def run(path: Path = SCORES_PATH) -> Path:
    model = joblib.load(MODEL_PATH)
    df = load_split(SCORE_SPLIT)
    if df[LABEL].notna().any():
        raise ValueError("the scoring cutoff must be unlabelled")
    client = CachedClient(ResponseCache(config.LLM_CACHE_PATH))  # replay only: never calls the LLM
    records = build_records(model, df, client)
    train = load_dataset()
    train = train[train["split"] == "train"]
    meta = {
        "cutoff_date": records[0]["cutoff_date"],
        "model": model.candidate.name,
        "email_threshold": model.threshold,
        "gain_scenario": {"name": MAIN_SCENARIO, **asdict(SCENARIOS[MAIN_SCENARIO])},
        "llm_model": DEFAULT_MODEL,
        "prompt_version": PROMPT_VERSION,
        "season": season_reference(train, int(df[SEASON_FEATURE].iloc[0])),
        "source": "Online Retail II, UCI Machine Learning Repository (CC BY 4.0)",
        "generated_by": "uv run python -m churn.score",
    }
    return write_scores(records, meta, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = run()
    summary = read_scores(path).summary()
    log.info("Scores: %s", path)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
