"""Retention actions proposed by an LLM from each customer's SHAP factors (D-022 to D-024).

Who is contacted, and through which channel, is decided in code by the rule of D-020: a
call only when its expected gain is positive, an email when the churn probability reaches
the threshold frozen in D-017, nothing otherwise. The LLM picks the action among those
allowed for the customer and writes the brief for the account manager: reasons citing the
customer's own factors, and talking points.

Every answer goes through guardrails: schema, allowed action, known factors, no discount
or other concession, no number missing from the fact sheet. A rejected answer is asked
again once with the list of problems, then replaced by a template built from the facts.
"""

import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from churn import explain
from churn.gain import MAIN_SCENARIO, SCENARIOS, VALUE_COLUMN, expected_gain
from churn.llm import DEFAULT_MODEL, CacheMiss, LLMClient, LLMError, LLMRequest
from churn.modeling import LABEL, ChurnModel

PROMPT_VERSION = "retention-v3"

# --- Action catalogue (business decision, D-022) ----------------------------------------------

ACTIONS = {
    "reactivation_call": "Account manager calls a regular customer whose orders are slowing "
    "down or overdue, to understand their needs and secure the next order.",
    "second_order_call": "Welcome call to a customer with a single purchase day in the last "
    "180 days, to help them place a second order.",
    "service_recovery_call": "Call to a customer whose cancellations raise the risk, to "
    "understand what went wrong (stock, delivery, errors) and fix it.",
    "reorder_reminder_email": "Personalised email from the account manager reminding the "
    "customer to restock, when a call is not worth its cost.",
    "no_action": "Low risk: no contact this quarter.",
}
CALL_ACTIONS = ("reactivation_call", "second_order_call", "service_recovery_call")
CANCELLATION_FEATURES = (
    "n_cancelled_invoices_180d",
    "cancelled_amount_180d",
    "cancellation_rate_180d",
)


def allowed_actions(
    proba: float, call_gain: float, one_time: bool, cancellations: float, threshold: float
) -> tuple[str, ...]:
    """Actions the LLM may choose from: the budget decision stays in code (D-020, D-017)."""
    if call_gain > 0:
        main = "second_order_call" if one_time else "reactivation_call"
        return (main, "service_recovery_call") if cancellations > 0 else (main,)
    if proba >= threshold:
        return ("reorder_reminder_email",)
    return ("no_action",)


# --- Fact sheet --------------------------------------------------------------------------------

RAISES, LOWERS = "raises risk", "lowers risk"  # the words customer_explanations uses
EFFECTS = (RAISES, LOWERS)
NOT_AVAILABLE = "not available (single purchase day)"
MONEY = {"sales_90d", "sales_180d", "avg_invoice_value_180d", "cancelled_amount_180d"}
YES_NO = {"is_one_time_buyer", "is_uk"}
SHARE = {"cancellation_rate_180d"}
ONE_DECIMAL = {"overdue_ratio"}


def money(value: float) -> str:
    """£1,234 ; pence kept below £10 so that a small positive gain does not read £0."""
    sign = "-" if value < 0 else ""
    amount = abs(value)
    return f"{sign}£{amount:,.2f}" if amount < 10 else f"{sign}£{amount:,.0f}"


def format_value(feature: str, value: float) -> str:
    """Values as the LLM and the account manager read them (and as numbers are checked)."""
    if value is None or np.isnan(value):
        return NOT_AVAILABLE
    if feature in YES_NO:
        return "yes" if value >= 0.5 else "no"
    if feature in MONEY:
        return money(value)
    if feature in SHARE:
        return f"{value:.0%}"
    if feature in ONE_DECIMAL:
        return f"{value:.1f}"
    return f"{value:,.0f}"


@dataclass(frozen=True)
class Factor:
    feature: str
    description: str
    value: str
    contribution: float = 0.0  # SHAP, log-odds: for charts, never shown to the LLM

    @property
    def available(self) -> bool:
        return self.value != NOT_AVAILABLE

    def shown(self, effect: str) -> dict:
        """The factor as the fact sheet lists it."""
        return {
            "feature": self.feature,
            "description": self.description,
            "value": self.value,
            "effect": effect,
        }


@dataclass(frozen=True)
class CustomerFacts:
    """Everything the LLM may use about one customer at one cutoff (never the label)."""

    customer_id: int
    cutoff_date: str
    one_time_buyer: bool
    country: str
    churn_probability: float
    value_90d: float  # net revenue of the 90 days before the cutoff (D-021)
    call_gain: float  # expected net gain of a call, central scenario (D-020)
    allowed: tuple[str, ...]
    raising: tuple[Factor, ...]
    lowering: tuple[Factor, ...]
    season_effect: float

    @property
    def factor_names(self) -> list[str]:
        return [f.feature for f in (*self.raising, *self.lowering)]

    @property
    def citable(self) -> list[str]:
        """Factors a reason may cite: the listed ones with a value."""
        return [f.feature for f in (*self.raising, *self.lowering) if f.available]

    @property
    def effects(self) -> dict[str, str]:
        """Effect of each listed factor, as the fact sheet states it."""
        return {
            **{f.feature: RAISES for f in self.raising},
            **{f.feature: LOWERS for f in self.lowering},
        }

    def sheet(self) -> dict:
        """The fact sheet shown to the LLM, with every number already formatted."""
        season = "raises" if self.season_effect > 0 else "lowers"
        return {
            "customer_id": int(self.customer_id),
            "cutoff_date": self.cutoff_date,
            "customer_type": (
                "new customer: a single purchase day in the last 180 days"
                if self.one_time_buyer
                else "regular customer: 2 or more purchase days in the last 180 days"
            ),
            "country": self.country,
            "churn_probability_next_90_days": f"{self.churn_probability:.0%}",
            "net_revenue_last_90_days": money(self.value_90d),
            "expected_net_gain_of_a_call": money(self.call_gain),
            "allowed_actions": list(self.allowed),
            "factors_raising_risk": [f.shown(RAISES) for f in self.raising],
            "factors_lowering_risk": [f.shown(LOWERS) for f in self.lowering],
            "season_effect": f"the season of this cutoff {season} the risk of every customer; "
            "it is not specific to this customer",
        }


def build_facts(model: ChurnModel, df: pd.DataFrame) -> list[CustomerFacts]:
    """One fact sheet per row of ``df`` (any cutoff, labelled or not)."""
    df = df.drop(columns=[LABEL], errors="ignore").reset_index(drop=True)  # never reachable
    explanation = explain.shap_explanation(model, df)
    explained = explain.customer_explanations(model, df, explanation)
    proba = model.predict_proba(df)
    value = df[VALUE_COLUMN].to_numpy(dtype=float)
    gain = expected_gain(proba, value, SCENARIOS[MAIN_SCENARIO])
    by_row = dict(tuple(explained.groupby(["customer_id", "cutoff_date"], sort=False)))
    facts = []
    for i, row in df.iterrows():
        rows = by_row.get((row["customer_id"], row["cutoff_date"]))
        factors = {RAISES: [], LOWERS: []}
        season = 0.0
        if rows is not None:
            season = float(rows["season_effect"].iloc[0])
            for r in rows.sort_values("rank").itertuples():
                factors[r.direction].append(
                    Factor(
                        r.feature,
                        r.label,
                        format_value(r.feature, r.value),
                        round(float(r.contribution), 4),
                    )
                )
        facts.append(
            CustomerFacts(
                customer_id=int(row["customer_id"]),
                cutoff_date=str(row["cutoff_date"])[:10],
                one_time_buyer=bool(row["is_one_time_buyer"]),
                country=str(row["last_country"]),
                churn_probability=float(proba[i]),
                value_90d=float(value[i]),
                call_gain=float(gain[i]),
                allowed=allowed_actions(
                    proba[i],
                    gain[i],
                    bool(row["is_one_time_buyer"]),
                    float(row["n_cancelled_invoices_180d"]),
                    model.threshold,
                ),
                raising=tuple(factors[RAISES]),
                lowering=tuple(factors[LOWERS]),
                season_effect=season,
            )
        )
    return facts


# --- Prompt and answer schema ---------------------------------------------------------------

SYSTEM_PROMPT = f"""\
You write retention briefs for the account managers of a UK online wholesaler of gifts and \
homeware. Its customers are mostly businesses (gift shops, resellers) that reorder regularly.

For one customer, you receive a fact sheet built from the churn model: the probability that \
the customer places no order in the next 90 days, their net revenue over the last 90 days, \
the expected net gain of a sales call, the factors that raise and lower this customer's \
risk (from the model's explanation, strongest first) and the actions allowed for them.

Actions:
{chr(10).join(f"- {name}: {text}" for name, text in ACTIONS.items() if name != "no_action")}

Your task:
1. Pick exactly one action from allowed_actions. The budget decision is already made: never \
pick or suggest another action.
2. Give 1 to 3 reasons. Each reason cites one factor of the fact sheet by its feature name, \
gives its effect exactly as the fact sheet lists it ("raises risk" or "lowers risk") and \
explains in plain words why it matters for this customer. At least one reason must cite a \
factor that raises the risk. A factor that lowers the risk may explain why the customer is \
worth the effort, never why they are at risk. Never cite a factor whose value is "not \
available": it only repeats that the customer has a single purchase day.
3. Write 2 or 3 short talking points the account manager can use in the call, or that the \
email should cover.
4. Write a one-sentence headline for the account manager.

Rules:
- Use only the facts given. Every number you write must appear exactly as written in the \
fact sheet; write ordinal words in letters ("second order").
- Never offer or mention a discount, rebate, voucher, free shipping, free samples, special \
price or any other commercial concession: none is approved.
- Never tell the customer they were scored or predicted to leave. Talk about their business: \
restocking, product range, service.
- The season effect is common to every customer of the cutoff: never present it as a reason \
specific to this customer.
- Write in English, concretely and briefly: headline at most 25 words, each reason and \
talking point at most 40 words.
"""


def user_prompt(facts: CustomerFacts) -> str:
    sheet = json.dumps(facts.sheet(), indent=2, ensure_ascii=False)
    return f"Fact sheet:\n{sheet}\n\nAnswer with the JSON object only."


def response_schema(facts: CustomerFacts) -> dict:
    """JSON schema of the answer; the enums restrict the action and the factors."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(facts.allowed)},
            "headline": {"type": "string"},
            "reasons": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "factor": {"type": "string", "enum": facts.citable},
                        "effect": {"type": "string", "enum": list(EFFECTS)},
                        "explanation": {"type": "string"},
                    },
                    "required": ["factor", "effect", "explanation"],
                    "additionalProperties": False,
                },
            },
            "talking_points": {
                "type": "array",
                "minItems": 2,
                "maxItems": 3,
                "items": {"type": "string"},
            },
        },
        "required": ["action", "headline", "reasons", "talking_points"],
        "additionalProperties": False,
    }


def _tag(facts: CustomerFacts, attempt: int) -> dict:
    return {
        "customer_id": facts.customer_id,
        "cutoff_date": facts.cutoff_date,
        "attempt": attempt,
        "prompt_version": PROMPT_VERSION,
    }


def build_request(facts: CustomerFacts, model: str = DEFAULT_MODEL) -> LLMRequest:
    return LLMRequest(
        SYSTEM_PROMPT, user_prompt(facts), response_schema(facts), model, tag=_tag(facts, 1)
    )


def build_retry_request(
    facts: CustomerFacts, previous: str, violations: Sequence[str], model: str = DEFAULT_MODEL
) -> LLMRequest:
    problems = "\n".join(f"- {v}" for v in violations)
    user = (
        f"{user_prompt(facts)}\n\nYour previous answer was rejected:\n{problems}\n\n"
        f"Previous answer:\n{previous}\n\nWrite a corrected answer that follows every rule."
    )
    return LLMRequest(SYSTEM_PROMPT, user, response_schema(facts), model, tag=_tag(facts, 2))


# --- Guardrails ---------------------------------------------------------------------------------

MAX_WORDS = {"headline": 25, "text": 40}
CONCESSION = re.compile(
    r"\b(?:discount\w*|rebates?|vouchers?|coupons?|promo(?:tion)?(?:al|s)?|cash ?back|"
    r"credit notes?|free (?:shipping|delivery|postage|samples?|gifts?|items?|products?)|"
    r"(?:price|prices) (?:cut|reduction|match|drop)s?|reduced prices?|"
    r"special (?:offer|price|deal|rate|terms)s?|money off|per ?cent off)\b|%\s*off\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    """Every number written with digits, thousands separators removed (1,234 -> 1234)."""
    return {float(m.group().replace(",", "")) for m in NUMBER.finditer(text)}


def known_numbers(facts: CustomerFacts) -> set[float]:
    """Numbers an answer may write: the fact sheet without its date (2011-09-01 is not 9 or 1).

    Field names stay in: they carry the windows ("last 90 days").
    """
    sheet = facts.sheet()
    del sheet["cutoff_date"]
    return numbers_in(json.dumps(sheet, ensure_ascii=False))


def _is_reason(reason) -> bool:
    return (
        isinstance(reason, dict)
        and set(reason) == {"factor", "effect", "explanation"}
        and all(isinstance(v, str) for v in reason.values())
    )


def answer_texts(answer: dict) -> list[str]:
    """Free texts of a well-typed answer: headline, reasons, then talking points."""
    reasons = [r["explanation"] for r in answer["reasons"]]
    return [answer["headline"], *reasons, *answer["talking_points"]]


def check_answer(text: str, facts: CustomerFacts) -> tuple[dict | None, list[str]]:
    """Parsed answer and the list of broken rules (empty when the answer is accepted)."""
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        return None, ["schema: the answer is not valid JSON"]
    if not isinstance(answer, dict):
        return None, ["schema: the answer is not a JSON object"]

    problems = []
    expected = {"action", "headline", "reasons", "talking_points"}
    if set(answer) != expected:
        return None, [f"schema: expected exactly the fields {sorted(expected)}"]
    reasons, points = answer["reasons"], answer["talking_points"]
    if (
        not isinstance(answer["action"], str)
        or not isinstance(answer["headline"], str)
        or not isinstance(reasons, list)
        or not isinstance(points, list)
        or not all(_is_reason(r) for r in reasons)
        or not all(isinstance(p, str) for p in points)
    ):
        return None, ["schema: wrong field types"]

    if answer["action"] not in facts.allowed:
        problems.append(f"action_not_allowed: {answer['action']!r} is not in allowed_actions")
    if not 1 <= len(reasons) <= 3:
        problems.append("schema: give 1 to 3 reasons")
    if not 2 <= len(points) <= 3:
        problems.append("schema: give 2 or 3 talking points")
    cited = [r["factor"] for r in reasons]
    unknown = sorted(set(cited) - set(facts.factor_names))
    if unknown:
        problems.append(f"unknown_factor: {', '.join(unknown)} not in the fact sheet")
    if len(set(cited)) < len(cited):
        problems.append("schema: each reason must cite a different factor")
    missing = sorted(set(cited) & (set(facts.factor_names) - set(facts.citable)))
    if missing:
        problems.append(f"unavailable_factor: {', '.join(missing)} has no value")
    risky = {f.feature for f in facts.raising if f.available}
    if risky and not set(cited) & risky:
        problems.append("no_risk_factor: cite at least one factor that raises the risk")
    effects = facts.effects
    wrong = sorted(
        r["factor"] for r in reasons if effects.get(r["factor"], r["effect"]) != r["effect"]
    )
    if wrong:
        problems.append(
            f"wrong_effect: {', '.join(wrong)} has the opposite effect in the fact sheet"
        )

    texts = answer_texts(answer)
    if any(not t.strip() for t in texts):
        problems.append("schema: empty text")
    if len(answer["headline"].split()) > MAX_WORDS["headline"]:
        problems.append(f"too_long: headline over {MAX_WORDS['headline']} words")
    if any(len(t.split()) > MAX_WORDS["text"] for t in texts[1:]):
        problems.append(f"too_long: a reason or talking point is over {MAX_WORDS['text']} words")

    concessions = sorted({m.group().lower() for t in texts for m in CONCESSION.finditer(t)})
    if concessions:
        problems.append(f"concession: mentions {', '.join(concessions)}; none is approved")
    known = known_numbers(facts)
    invented = sorted(numbers_in(" ".join(texts)) - known)
    if invented:
        shown = ", ".join(f"{n:g}" for n in invented)
        problems.append(f"invented_number: {shown} not in the fact sheet")
    return answer, problems


def violation_types(violations: Sequence[str]) -> list[str]:
    return sorted({v.split(":", 1)[0] for v in violations})


# --- Recommendations ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Recommendation:
    customer_id: int
    cutoff_date: str
    action: str
    headline: str
    reasons: tuple[dict, ...]
    talking_points: tuple[str, ...]
    source: str  # "llm", "llm_retry" (accepted after one retry), "template" or "rule"
    first_violations: tuple[str, ...] = ()
    retry_violations: tuple[str, ...] = ()
    note: str = ""
    usage: tuple[dict, ...] = field(default=(), compare=False)

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "usage"}
        out["reasons"] = [dict(r) for r in self.reasons]
        for key in ("talking_points", "first_violations", "retry_violations"):
            out[key] = list(out[key])
        return out


def reference_action(facts: CustomerFacts) -> str:
    """Simple rule, the baseline the LLM's choice is compared with (and the template's choice)."""
    if "service_recovery_call" in facts.allowed and {f.feature for f in facts.raising} & set(
        CANCELLATION_FEATURES
    ):
        return "service_recovery_call"
    return facts.allowed[0]


TEMPLATE_POINTS = {
    "reactivation_call": (
        "Ask how the products from their last orders are selling.",
        "Ask what they need to restock for the coming weeks.",
    ),
    "second_order_call": (
        "Thank them for their first order and ask how the products sold.",
        "Help them choose products for a second order.",
    ),
    "service_recovery_call": (
        "Ask what went wrong with the cancelled orders: stock, delivery or errors.",
        "Agree on how to avoid it on their next order.",
    ),
    "reorder_reminder_email": (
        "Remind them of the products they usually order.",
        "Invite them to restock before they run out.",
    ),
}
TEMPLATE_HEADLINES = {
    "reactivation_call": "Call to secure the next order of a regular customer at risk.",
    "second_order_call": "Welcome call to help a new customer place a second order.",
    "service_recovery_call": "Call to understand the recent cancellations and fix them.",
    "reorder_reminder_email": "Send a restocking reminder email.",
}


def _factor_sentence(factor: Factor) -> str:
    return f"{factor.description[0].upper()}{factor.description[1:]}: {factor.value}."


def template_recommendation(facts: CustomerFacts, **extra) -> Recommendation:
    """Deterministic brief from the facts alone: used when no valid LLM answer exists."""
    action = reference_action(facts)
    reasons = tuple(
        {"factor": f.feature, "effect": RAISES, "explanation": _factor_sentence(f)}
        for f in [f for f in facts.raising if f.available][:2]
    )
    return Recommendation(
        facts.customer_id,
        facts.cutoff_date,
        action,
        TEMPLATE_HEADLINES[action],
        reasons,
        TEMPLATE_POINTS[action],
        source="template",
        **extra,
    )


def no_action_recommendation(facts: CustomerFacts) -> Recommendation:
    reasons = tuple(
        {"factor": f.feature, "effect": LOWERS, "explanation": _factor_sentence(f)}
        for f in [f for f in facts.lowering if f.available][:2]
    )
    return Recommendation(
        facts.customer_id,
        facts.cutoff_date,
        "no_action",
        "Low risk: no contact this quarter.",
        reasons,
        (),
        source="rule",
    )


def _from_answer(facts: CustomerFacts, answer: dict, source: str, **extra) -> Recommendation:
    return Recommendation(
        facts.customer_id,
        facts.cutoff_date,
        answer["action"],
        answer["headline"],
        tuple(dict(r) for r in answer["reasons"]),
        tuple(answer["talking_points"]),
        source=source,
        **extra,
    )


def recommend(
    facts: CustomerFacts, client: LLMClient, model: str = DEFAULT_MODEL
) -> Recommendation:
    """LLM brief checked by the guardrails, one retry, then the template."""
    if facts.allowed == ("no_action",):
        return no_action_recommendation(facts)
    try:
        first = client.complete(build_request(facts, model))
    except CacheMiss:
        return template_recommendation(facts, note="not in the LLM cache")
    except LLMError as exc:
        return template_recommendation(facts, note=f"LLM error: {exc}")
    answer, violations = check_answer(first.text, facts)
    if not violations:
        return _from_answer(facts, answer, "llm", usage=(first.usage,))

    retry = build_retry_request(facts, first.text, violations, model)
    try:
        second = client.complete(retry)
    except LLMError as exc:
        return template_recommendation(
            facts, first_violations=tuple(violations), note=f"retry failed: {exc}"
        )
    answer, retry_violations = check_answer(second.text, facts)
    if not retry_violations:
        return _from_answer(
            facts,
            answer,
            "llm_retry",
            first_violations=tuple(violations),
            usage=(first.usage, second.usage),
        )
    return template_recommendation(
        facts,
        first_violations=tuple(violations),
        retry_violations=tuple(retry_violations),
        usage=(first.usage, second.usage),
    )


def recommend_many(
    facts: Sequence[CustomerFacts],
    client: LLMClient,
    model: str = DEFAULT_MODEL,
    workers: int = 1,
) -> list[Recommendation]:
    """Recommendations in the order of ``facts`` (several CLI calls run at once if workers > 1)."""
    if workers <= 1:
        return [recommend(f, client, model) for f in facts]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda f: recommend(f, client, model), facts))
