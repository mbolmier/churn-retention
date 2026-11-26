"""Churn models: an RFM rule, logistic regression and LightGBM (decisions D-015 to D-017).

Everything that is fitted or tuned here sees only two splits:
- ``train``: model fitting, and every preprocessing step (quantiles, medians, scaling);
- ``validation`` (one later cutoff): early stopping, model choice, calibration, threshold.

``select_model`` takes those two frames only: the test cutoff cannot reach it.
"""

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from churn import config

DATASET_TABLE = "marts.churn_dataset"
LABEL = "churned"
SEGMENT = "is_one_time_buyer"

# Explicit allow-list (D-015). Never `select *`: a new dbt column must be added here on purpose.
BEHAVIOUR_FEATURES = [
    "recency_days",
    "tenure_days_capped",
    "is_one_time_buyer",
    "n_purchase_days_30d",
    "n_purchase_days_90d",
    "n_purchase_days_180d",
    "n_invoices_90d",
    "n_invoices_180d",
    "sales_90d",
    "sales_180d",
    "avg_invoice_value_180d",
    "n_distinct_products_180d",
    "n_cancelled_invoices_180d",
    "cancelled_amount_180d",
    "cancellation_rate_180d",
    "avg_days_between_purchases",
    "overdue_ratio",
    "is_uk",
]
SEASON_FEATURE = "cutoff_month"
FEATURE_SETS = {
    "behaviour": BEHAVIOUR_FEATURES,
    "behaviour+month": [*BEHAVIOUR_FEATURES, SEASON_FEATURE],
}

# Identifiers, dates, raw text, the business value (gain curve, D-021) and the label:
# never model inputs.
NOT_FEATURES = (
    "customer_id",
    "cutoff_date",
    "split",
    "last_purchase_day",
    "last_country",
    "net_sales_90d",
    LABEL,
)

# Skewed counts and amounts go through log1p before the linear model.
LOG_FEATURES = [
    "n_purchase_days_30d",
    "n_purchase_days_90d",
    "n_purchase_days_180d",
    "n_invoices_90d",
    "n_invoices_180d",
    "sales_90d",
    "sales_180d",
    "avg_invoice_value_180d",
    "n_distinct_products_180d",
    "n_cancelled_invoices_180d",
    "cancelled_amount_180d",
    "cancellation_rate_180d",
    "overdue_ratio",
]

LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0)
LGBM_BASE_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "n_estimators": 5000,  # upper bound: early stopping decides
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
LGBM_GRID = [
    {"num_leaves": leaves, "min_child_samples": min_child}
    for leaves in (7, 15, 31)
    for min_child in (20, 100)
]
EARLY_STOPPING_ROUNDS = 100


def load_dataset(warehouse: Path = config.WAREHOUSE_PATH) -> pd.DataFrame:
    """All labelled (customer, cutoff) rows; the unlabelled scoring cutoff is left out."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        df = con.execute(
            f"SELECT * FROM {DATASET_TABLE} WHERE split <> 'score' "
            "ORDER BY cutoff_date, customer_id"
        ).df()
    df[LABEL] = df[LABEL].astype(int)
    return df


def load_split(split: str, warehouse: Path = config.WAREHOUSE_PATH) -> pd.DataFrame:
    """The rows of one split, including the unlabelled scoring cutoff (label left as is)."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        return con.execute(
            f"SELECT * FROM {DATASET_TABLE} WHERE split = ? ORDER BY cutoff_date, customer_id",
            [split],
        ).df()


def split_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frames = {name: part.reset_index(drop=True) for name, part in df.groupby("split")}
    missing = {"train", "validation", "test"} - frames.keys()
    if missing:
        raise ValueError(f"missing splits: {sorted(missing)}")
    return frames


def feature_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Model inputs: the listed columns only, as floats (booleans become 0/1)."""
    forbidden = set(features) & set(NOT_FEATURES)
    if forbidden:
        raise ValueError(f"not allowed as features: {sorted(forbidden)}")
    return df[features].astype(float)


# --- RFM rule -------------------------------------------------------------------------


@dataclass
class RFMRule:
    """Risk = mean percentile rank of recency, low frequency and low spend (no label used).

    Ranks are taken against the training rows, so a customer's score does not depend on
    who else is scored with them.
    """

    recency: str = "recency_days"
    frequency: str = "n_purchase_days_180d"
    monetary: str = "sales_180d"
    reference: dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "RFMRule":
        self.reference = {
            col: np.sort(train[col].to_numpy(dtype=float))
            for col in (self.recency, self.frequency, self.monetary)
        }
        return self

    def _percentile(self, df: pd.DataFrame, col: str) -> np.ndarray:
        # Mid-rank percentile: ties get the average of "strictly below" and "at or below".
        ref = self.reference[col]
        values = df[col].to_numpy(dtype=float)
        below = np.searchsorted(ref, values, side="left")
        at_or_below = np.searchsorted(ref, values, side="right")
        return (below + at_or_below) / (2 * len(ref))

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.reference:
            raise RuntimeError("RFMRule.fit must be called first")
        late = self._percentile(df, self.recency)
        rare = 1 - self._percentile(df, self.frequency)
        small = 1 - self._percentile(df, self.monetary)
        return (late + rare + small) / 3


# --- Logistic regression ---------------------------------------------------------------


def make_logistic(features: list[str], C: float) -> Pipeline:
    """log1p on skewed columns, median imputation, scaling, then logistic regression.

    Every step is fitted inside ``Pipeline.fit``, i.e. on the training rows only.
    """
    log_cols = [c for c in features if c in LOG_FEATURES]
    other_cols = [c for c in features if c not in LOG_FEATURES]
    prepare = ColumnTransformer(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), log_cols),
            ("keep", "passthrough", other_cols),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(
        prepare,
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000),
    )


# --- LightGBM ------------------------------------------------------------------------


def fit_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict,
) -> lgb.LGBMClassifier:
    """Train on train, stop when the validation log loss stops improving."""
    model = lgb.LGBMClassifier(**{**LGBM_BASE_PARAMS, **params})
    model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


# --- Calibration and threshold -------------------------------------------------------------


def raw_score(model, X: pd.DataFrame) -> np.ndarray:
    """Model output on the log-odds scale (what Platt scaling takes as input)."""
    if isinstance(model, lgb.LGBMClassifier):
        return model.predict(X, raw_score=True)
    return model.decision_function(X)


@dataclass
class PlattCalibrator:
    """p = sigmoid(a * raw_score + b), with a and b fitted on the validation cutoff."""

    a: float = 1.0
    b: float = 0.0

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(C=np.inf).fit(np.asarray(raw).reshape(-1, 1), y)  # no penalty
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * np.asarray(raw) + self.b)))


def best_f1_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Probability threshold with the highest F1 (ties: the highest threshold)."""
    candidates = np.unique(np.round(proba, 4))
    scores = [f1_score(y, proba >= t) for t in candidates]
    best = max(range(len(candidates)), key=lambda i: (scores[i], candidates[i]))
    return float(candidates[best])


# --- Selection on the validation cutoff ------------------------------------------------------


@dataclass
class Candidate:
    family: str  # "logistic" or "lightgbm"
    feature_set: str
    params: dict
    model: object
    val_pr_auc: float
    val_log_loss: float
    n_trees: int | None = None

    @property
    def name(self) -> str:
        details = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.family} [{self.feature_set}] ({details})"

    @property
    def features(self) -> list[str]:
        return FEATURE_SETS[self.feature_set]


@dataclass
class ChurnModel:
    """Frozen model: candidate + calibration + threshold, ready to score new cutoffs."""

    candidate: Candidate
    calibrator: PlattCalibrator
    threshold: float

    @property
    def features(self) -> list[str]:
        return self.candidate.features

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = feature_matrix(df, self.features)
        return self.calibrator.transform(raw_score(self.candidate.model, X))


@dataclass
class Selection:
    rfm: RFMRule
    candidates: list[Candidate]
    best_logistic: Candidate
    best_lightgbm: Candidate
    final: ChurnModel


def _score_candidate(model, X_val: pd.DataFrame, y_val: pd.Series) -> tuple[float, float]:
    proba = model.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, proba), log_loss(y_val, proba)


def select_model(train: pd.DataFrame, validation: pd.DataFrame) -> Selection:
    """Fit every candidate on train, choose and calibrate on validation (D-016, D-017)."""
    y_train, y_val = train[LABEL], validation[LABEL]
    candidates: list[Candidate] = []

    for set_name, features in FEATURE_SETS.items():
        X_train, X_val = feature_matrix(train, features), feature_matrix(validation, features)

        for C in LOGISTIC_C_GRID:
            model = make_logistic(features, C).fit(X_train, y_train)
            pr_auc, loss = _score_candidate(model, X_val, y_val)
            candidates.append(Candidate("logistic", set_name, {"C": C}, model, pr_auc, loss))

        for params in LGBM_GRID:
            model = fit_lightgbm(X_train, y_train, X_val, y_val, params)
            pr_auc, loss = _score_candidate(model, X_val, y_val)
            candidates.append(
                Candidate("lightgbm", set_name, params, model, pr_auc, loss, model.best_iteration_)
            )

    def best(family: str | None = None) -> Candidate:
        pool = [c for c in candidates if family in (None, c.family)]
        # Highest validation PR-AUC; on a tie, prefer the model without the month (D-015).
        return max(pool, key=lambda c: (c.val_pr_auc, c.feature_set == "behaviour"))

    winner = best()
    X_val = feature_matrix(validation, winner.features)
    raw_val = raw_score(winner.model, X_val)
    calibrator = PlattCalibrator().fit(raw_val, y_val.to_numpy())
    threshold = best_f1_threshold(y_val.to_numpy(), calibrator.transform(raw_val))

    return Selection(
        rfm=RFMRule().fit(train),
        candidates=candidates,
        best_logistic=best("logistic"),
        best_lightgbm=best("lightgbm"),
        final=ChurnModel(winner, calibrator, threshold),
    )
