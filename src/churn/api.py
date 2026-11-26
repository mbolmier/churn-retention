"""Scoring API: serves the batch scores of the scoring cutoff (decision D-025).

Usage:
    uv run uvicorn churn.api:app --reload        # http://127.0.0.1:8000/docs
"""

from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from churn.serving import ACTION_ORDER, load_scores

Action = Literal[ACTION_ORDER]  # type: ignore[valid-type]


class Factor(BaseModel):
    feature: str
    description: str
    value: str
    contribution: float  # SHAP, log-odds


class Reason(BaseModel):
    factor: str
    effect: str
    explanation: str


class Brief(BaseModel):
    action: str
    headline: str
    reasons: list[Reason]
    talking_points: list[str]
    source: str  # "llm", "llm_retry", "template" or "rule"
    note: str
    first_violations: list[str]
    retry_violations: list[str]


class CustomerSummary(BaseModel):
    customer_id: int
    country: str
    segment: str
    churn_probability: float
    net_sales_90d: float
    call_gain: float
    action: str
    brief_source: str


class Customer(BaseModel):
    customer_id: int
    cutoff_date: str
    country: str
    segment: str
    churn_probability: float
    net_sales_90d: float
    call_gain: float
    allowed_actions: list[str]
    factors_raising_risk: list[Factor]
    factors_lowering_risk: list[Factor]
    season_effect: float
    recommendation: Brief


app = FastAPI(
    title="churn-retention scoring API",
    description=(
        "Churn risk, SHAP factors and retention brief of every active customer at the "
        "scoring cutoff (batch scores, see docs/decisions.md D-025). Data: Online Retail II, "
        "UCI Machine Learning Repository (CC BY 4.0)."
    ),
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    scores = load_scores()
    return {
        "status": "ok",
        "cutoff_date": scores.meta["cutoff_date"],
        "customers": len(scores.customers),
    }


@app.get("/summary")
def summary() -> dict:
    return load_scores().summary()


@app.get("/customers", response_model=list[CustomerSummary])
def customers(
    action: Action | None = None,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> list[dict]:
    """Customers in priority order (highest expected gain of a call first)."""
    rows = load_scores().select(action, limit, offset)
    return [
        {
            **{k: c[k] for k in CustomerSummary.model_fields if k in c},
            "action": c["recommendation"]["action"],
            "brief_source": c["recommendation"]["source"],
        }
        for c in rows
    ]


@app.get("/customers/{customer_id}", response_model=Customer)
def customer(customer_id: int) -> dict:
    found = load_scores().get(customer_id)
    if found is None:
        raise HTTPException(404, f"customer {customer_id} is not active at the scoring cutoff")
    return found
