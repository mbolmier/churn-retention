"""Read the batch scores of the scoring cutoff, for the API and the app (decision D-025).

Light on purpose: only pyarrow, so the serving image and the online demo do not carry the
training stack (dbt, LightGBM, SHAP, MLflow). The file is written by
``uv run python -m churn.score`` and versioned in the repository: one row per customer,
highest priority first, and the run's metadata as JSON in the Parquet schema.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from churn import config

SCORES_PATH = Path(
    os.environ.get("CHURN_SCORES_PATH", config.PROJECT_ROOT / "app_data" / "scores.parquet")
)
META_KEY = b"churn_retention"
ACTION_ORDER = (
    "service_recovery_call",
    "reactivation_call",
    "second_order_call",
    "reorder_reminder_email",
    "no_action",
)
CALLS = ACTION_ORDER[:3]


@dataclass(frozen=True)
class Scores:
    """All customers of one cutoff, highest priority first (expected gain of a call)."""

    customers: tuple[dict, ...]
    meta: dict

    @property
    def by_id(self) -> dict[int, dict]:
        return {c["customer_id"]: c for c in self.customers}

    def get(self, customer_id: int) -> dict | None:
        return self.by_id.get(customer_id)

    def select(self, action: str | None = None, limit: int | None = None, offset: int = 0):
        rows = [c for c in self.customers if action in (None, c["recommendation"]["action"])]
        end = None if limit is None else offset + limit
        return rows[offset:end]

    def summary(self) -> dict:
        actions = Counter(c["recommendation"]["action"] for c in self.customers)
        sources = Counter(c["recommendation"]["source"] for c in self.customers)
        calls = [c for c in self.customers if c["recommendation"]["action"] in CALLS]
        return {
            **self.meta,
            "customers": len(self.customers),
            "actions": {a: actions.get(a, 0) for a in ACTION_ORDER},
            "brief_sources": dict(sorted(sources.items())),
            "mean_churn_probability": _mean(c["churn_probability"] for c in self.customers),
            "expected_gain_of_the_calls": round(sum(c["call_gain"] for c in calls), 2),
            "net_revenue_90d_of_the_called": round(sum(c["net_sales_90d"] for c in calls), 2),
        }


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0


def read_scores(path: Path = SCORES_PATH) -> Scores:
    """Customers already in priority order, and the metadata of the scoring run."""
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[META_KEY])
    customers = tuple(table.to_pylist())
    if meta.get("customers") != len(customers):
        raise ValueError(f"{path}: metadata says {meta.get('customers')} customers")
    return Scores(customers, meta)


def load_scores(path: Path = SCORES_PATH) -> Scores:
    """Cached read for the API and the app, read again as soon as the file changes.

    The cache key includes the file's modification time and size: when a new release
    replaces ``scores.parquet`` (a push to ``main`` that Streamlit pulls), a long-running
    process serves the new scores without a restart.
    """
    stat = Path(path).stat()
    return _read_cached(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _read_cached(path: str, mtime_ns: int, size: int) -> Scores:
    return read_scores(Path(path))
