"""Evaluation of the retention LLM layer on small fixed samples (decision D-024).

Three samples, drawn with a fixed seed:
- ``dev``: validation cutoff (2011-06-01), used to write and adjust the prompt;
- ``eval``: test cutoff (2011-09-01), answered once with the frozen prompt: the reported numbers;
- ``demo``: scoring cutoff (2011-12-10), the customers the app shows first (highest call gain).

The checks are automatic (guardrails, agreement with a simple rule); the usefulness of the
texts is left to a human review sheet. No label is read: the LLM layer is not a churn model.

Usage:
    uv run python -m churn.llm_eval              # replays the versioned cache (no login, no key)
    uv run python -m churn.llm_eval --live       # asks Claude for missing answers (login)
"""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn import config
from churn.audit import to_markdown
from churn.llm import DEFAULT_EFFORT, DEFAULT_MODEL, CachedClient, ClaudeCodeClient, ResponseCache
from churn.modeling import load_split
from churn.retention import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    CustomerFacts,
    Recommendation,
    build_facts,
    recommend_many,
    reference_action,
    user_prompt,
    violation_types,
)
from churn.train import MODEL_PATH

log = logging.getLogger(__name__)

REPORT_PATH = config.DOCS_DIR / "llm_evaluation.md"
SEED = 7
SAMPLES = {
    "dev": (
        "validation",
        {
            "call, new customer": 4,
            "call, regular customer": 4,
            "call, with cancellations": 4,
            "email": 4,
        },
    ),
    "eval": (
        "test",
        {
            "call, new customer": 12,
            "call, regular customer": 12,
            "call, with cancellations": 12,
            "email": 14,
        },
    ),
}
DEMO_SPLIT, DEMO_SIZES = "score", {"call": 100, "email": 50}
RULES = (
    "invented_number",
    "concession",
    "action_not_allowed",
    "unknown_factor",
    "unavailable_factor",
    "no_risk_factor",
    "wrong_effect",
    "too_long",
    "schema",
)
REVIEW_SIZE = 10
# Same eval customers with a smaller model: shows the guardrails fire on real answers.
CONTROL_MODEL = "claude-haiku-5-5"
COLUMNS = ("dev", "eval", "control", "demo")


def group_of(facts: CustomerFacts) -> str:
    if facts.allowed == ("no_action",):
        return "no action"
    if facts.allowed == ("reorder_reminder_email",):
        return "email"
    if "service_recovery_call" in facts.allowed:
        return "call, with cancellations"
    return "call, new customer" if facts.one_time_buyer else "call, regular customer"


def draw_sample(
    facts: Sequence[CustomerFacts], sizes: dict[str, int], seed: int = SEED
) -> list[CustomerFacts]:
    """Stratified sample without replacement, in customer order (deterministic)."""
    rng = np.random.default_rng(seed)
    picked = []
    for group, size in sizes.items():
        pool = sorted((f for f in facts if group_of(f) == group), key=lambda f: f.customer_id)
        chosen = rng.choice(len(pool), size=min(size, len(pool)), replace=False)
        picked += [pool[i] for i in sorted(chosen)]
    return sorted(picked, key=lambda f: f.customer_id)


def demo_sample(facts: Sequence[CustomerFacts], sizes: dict[str, int] = DEMO_SIZES):
    """Customers the app lists first: highest expected gain of a call, calls then emails."""
    calls = [f for f in facts if group_of(f).startswith("call")]
    emails = [f for f in facts if group_of(f) == "email"]
    by_gain = lambda fs: sorted(fs, key=lambda f: (-f.call_gain, f.customer_id))  # noqa: E731
    return by_gain(calls)[: sizes["call"]] + by_gain(emails)[: sizes["email"]]


def summarize(facts: Sequence[CustomerFacts], recs: Sequence[Recommendation]) -> dict:
    n = len(recs)
    first = Counter(t for r in recs for t in violation_types(r.first_violations))
    choices = [
        (f, r)
        for f, r in zip(facts, recs, strict=True)
        if len(f.allowed) > 1 and r.source != "template"
    ]
    usage = [u for r in recs for u in r.usage]
    return {
        "customers": n,
        "accepted on the first answer": sum(r.source == "llm" for r in recs),
        "accepted after one retry": sum(r.source == "llm_retry" for r in recs),
        "template: still rejected": sum(
            r.source == "template" and bool(r.retry_violations) for r in recs
        ),
        "template: no LLM answer": sum(
            r.source == "template" and not r.retry_violations for r in recs
        ),
        **{f"first answers breaking: {rule}": first.get(rule, 0) for rule in RULES},
        "choice between two calls: same as the rule": (
            f"{sum(r.action == reference_action(f) for f, r in choices)} / {len(choices)}"
        ),
        "median input tokens per answer": _median(u.get("input_tokens") for u in usage),
        "median output tokens per answer": _median(u.get("output_tokens") for u in usage),
        "median seconds per answer": _median(
            (u.get("duration_ms") or 0) / 1000 for u in usage if u.get("duration_ms")
        ),
    }


def _median(values) -> float | str:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else "n/a"


def run_samples(model, client, workers: int = 4) -> dict[str, tuple[list, list]]:
    out = {}
    for name, (split, sizes) in SAMPLES.items():
        facts = draw_sample(build_facts(model, load_split(split)), sizes)
        log.info("%s: %d customers from %s", name, len(facts), split)
        out[name] = (facts, recommend_many(facts, client, workers=workers))
    eval_facts = out["eval"][0]
    log.info("control: the %d eval customers with %s", len(eval_facts), CONTROL_MODEL)
    out["control"] = (
        eval_facts,
        recommend_many(eval_facts, client, model=CONTROL_MODEL, workers=workers),
    )
    demo = demo_sample(build_facts(model, load_split(DEMO_SPLIT)))
    log.info("demo: %d customers from %s", len(demo), DEMO_SPLIT)
    out["demo"] = (demo, recommend_many(demo, client, workers=workers))
    return out


# --- Report ---------------------------------------------------------------------------------


def _brief(f: CustomerFacts, r: Recommendation) -> str:
    reasons = "\n".join(
        f"  - `{x['factor']}` ({x['effect']}): {x['explanation']}" for x in r.reasons
    )
    points = "\n".join(f"  - {p}" for p in r.talking_points)
    return (
        f"**Customer {f.customer_id}** ({group_of(f)}, churn probability "
        f"{f.churn_probability:.0%}, allowed: {', '.join(f.allowed)}). "
        f"Action: `{r.action}` ({r.source}).\n\n"
        f"- Headline: {r.headline}\n- Reasons:\n{reasons}\n- Talking points:\n{points}\n"
    )


def _rejected(pairs) -> list[str]:
    return [
        f"- Customer {f.customer_id} ({r.source}): " + "; ".join(r.first_violations)
        for f, r in pairs
        if r.first_violations
    ]


def render_report(results: dict, cache_size: int, model: str, effort: str) -> str:
    table = (
        pd.DataFrame({name: summarize(*results[name]) for name in COLUMNS})
        .rename_axis("measure")
        .reset_index()
    )
    eval_facts, eval_recs = results["eval"]
    pairs = list(zip(eval_facts, eval_recs, strict=True))

    disagreements = [
        f"- Customer {f.customer_id}: rule `{reference_action(f)}`, LLM `{r.action}`. "
        f"{r.reasons[0]['explanation']}"
        for f, r in pairs
        if len(f.allowed) > 1 and r.source != "template" and r.action != reference_action(f)
    ]
    rejected = _rejected(pairs)
    control_rejected = _rejected(zip(*results["control"], strict=True))
    examples = []
    for group in (
        "call, new customer",
        "call, regular customer",
        "call, with cancellations",
        "email",
    ):
        match = next(((f, r) for f, r in pairs if group_of(f) == group), None)
        if match:
            examples.append(_brief(*match))
    review = pairs[:: max(1, len(pairs) // REVIEW_SIZE)][:REVIEW_SIZE]
    review_rows = "\n".join(
        f"| {f.customer_id} | `{r.action}` | {r.headline} | | |" for f, r in review
    )
    sample_facts, sample_rec = pairs[0]
    answer = {
        "action": sample_rec.action,
        "headline": sample_rec.headline,
        "reasons": list(sample_rec.reasons),
        "talking_points": list(sample_rec.talking_points),
    }

    return f"""# LLM retention layer: evaluation (step 7)

Generated by `uv run python -m churn.llm_eval`, from the versioned answers in
`llm_cache/retention.jsonl` (no login or API key needed to regenerate it). Decisions:
D-022 to D-024 in [decisions.md](decisions.md).

- **What the LLM decides.** The action, among those the gain rule allows for the customer
  (D-020: a call only if its expected gain is positive; an email if the churn probability
  reaches the frozen threshold; otherwise no contact and no LLM call), and the brief for the
  account manager: headline, reasons citing the customer's own SHAP factors, talking points.
- **Model.** `{model}` through Claude Code in print mode (`claude -p --json-schema`), effort
  `{effort}`, prompt `{PROMPT_VERSION}`. {cache_size} answers in the cache.
- **Guardrails.** JSON schema (the action and the cited factors are restricted to the allowed
  values), no discount or other concession, no number missing from the fact sheet, length
  limits, at least one risk-raising factor cited. A rejected answer is asked again once with
  the list of problems, then replaced by a template built from the facts.
- **Samples.** `dev`: {len(results["dev"][0])} validation customers, used to write the prompt.
  `eval`: {len(eval_facts)} test customers, stratified by group, answered once with the frozen
  prompt. `control`: the same eval customers answered by a smaller model,
  `{CONTROL_MODEL}`, to check that the guardrails catch real mistakes (not used anywhere
  else). `demo`: the {len(results["demo"][0])} scoring-cutoff customers with the highest
  expected gain of a call ({DEMO_SIZES["call"]} calls, {DEMO_SIZES["email"]} emails), shown
  first in the app.

## Results

{to_markdown(table)}

The rule used for comparison: a service recovery call when a cancellation feature is among
the factors raising the risk, the segment's call otherwise. It only applies to customers
allowed two calls. Disagreeing with it is not an error in itself: the cases are listed below.

### Answers rejected at first (eval)

{chr(10).join(rejected) or "None."}

### Answers rejected at first (control, {CONTROL_MODEL})

{chr(10).join(control_rejected) or "None."}

### Choices different from the rule (eval)

{chr(10).join(disagreements) or "None."}

## Examples (eval)

{chr(10).join(examples)}

## What the LLM receives

System prompt (identical for every customer):

```text
{SYSTEM_PROMPT}```

User prompt for customer {sample_facts.customer_id}:

```text
{user_prompt(sample_facts)}
```

Answer:

```json
{json.dumps(answer, indent=2, ensure_ascii=False)}
```

## Human review (to fill in)

Ten eval answers, one every few customers. For each: are the reasons true to the fact sheet,
and would an account manager use the talking points (1 = no, 2 = partly, 3 = yes)?

| customer | action | headline | faithful (yes/no) | useful (1-3) |
|---|---|---|---|---|
{review_rows}

## Limits

- No real answer broke a rule, even from the smaller control model: with the action and the
  factors restricted by the schema, the rules are easy to follow. The guardrails' ability to
  catch a broken rule is shown by the unit tests, with fabricated answers.
- The number check verifies that each number appears in the fact sheet, not that it is
  attached to the right fact; and it reads digits only ("three months" is not checked).
- Faithfulness beyond numbers (an invented fact without a number) is only covered by the
  human review; no LLM judges another LLM here.
- The cache holds answers for these samples only; any other customer gets the template.
- Whether an action really keeps a customer is not measured: that needs a campaign with a
  control group (D-020).
"""


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="ask Claude for missing answers")
    parser.add_argument("--workers", type=int, default=4, help="parallel Claude Code calls")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)

    model = joblib.load(MODEL_PATH)
    cache = ResponseCache(config.LLM_CACHE_PATH)
    client = CachedClient(cache, live=ClaudeCodeClient() if args.live else None)
    try:
        results = run_samples(model, client, workers=args.workers if args.live else 1)
    except BaseException:
        if args.live:
            cache.save()  # keep the answers already paid for, stale ones included
        raise
    if args.live:
        stale = cache.keep_only(client.used)  # only after a complete run
        cache.save()
        log.info("Cache: %d answers (%d stale dropped) in %s", len(cache), stale, cache.path)
    args.report.write_text(
        render_report(results, len(cache), DEFAULT_MODEL, DEFAULT_EFFORT), encoding="utf-8"
    )
    log.info("Report: %s", args.report)
    for name in COLUMNS:
        print(name, json.dumps(summarize(*results[name]), indent=1))


if __name__ == "__main__":
    main()
