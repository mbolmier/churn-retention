"""Evaluation of the retention LLM layer on small fixed samples (decision D-024).

Samples, drawn with a fixed seed:
- ``dev``: validation cutoff (2011-06-01), the only one asked live while writing the prompt;
- ``eval``: test cutoff (2011-09-01), answered with the frozen prompt: the reported numbers;
- ``control``: the eval customers with a smaller model, to see if the guardrails ever fire;
- ``demo``: scoring cutoff (2011-12-10), the customers the app shows first (highest call gain).

The code enforces the protocol: a live run asks Claude for the dev sample only unless
``--final`` is given; every final run is logged in ``llm_cache/eval_runs.json``; a prompt
version different from the one the test sample was first answered with is refused without
``--second-look``. The checks are automatic (guardrails, agreement with a simple rule); the
usefulness of the texts is left to a human review. No label is read.

Usage:
    uv run python -m churn.llm_eval                  # replays the versioned cache (no login)
    uv run python -m churn.llm_eval --live           # prompt work: asks Claude for dev only
    uv run python -m churn.llm_eval --live --final   # frozen prompt: eval, control and demo too
"""

import argparse
import json
import logging
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from churn import config
from churn.audit import to_markdown
from churn.llm import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    GENERATION_CONTEXT,
    CachedClient,
    ClaudeCodeClient,
    ResponseCache,
)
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
RUNS_PATH = config.LLM_CACHE_PATH.parent / "eval_runs.json"
STALE_PATH = config.LLM_CACHE_PATH.parent / "stale.jsonl"  # answers of older prompts, kept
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
FINAL = ("eval", "control", "demo")  # asked live only with --final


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


def run_samples(model, clients: dict, workers: int = 4) -> dict[str, tuple[list, list]]:
    """Answers for every sample; ``clients`` says which ones may ask Claude (cache misses)."""
    out = {}
    for name, (split, sizes) in SAMPLES.items():
        facts = draw_sample(build_facts(model, load_split(split)), sizes)
        log.info("%s: %d customers from %s", name, len(facts), split)
        out[name] = (facts, recommend_many(facts, clients[name], workers=workers))
    eval_facts = out["eval"][0]
    log.info("control: the %d eval customers with %s", len(eval_facts), CONTROL_MODEL)
    control = recommend_many(eval_facts, clients["control"], CONTROL_MODEL, workers=workers)
    out["control"] = (eval_facts, control)
    demo = demo_sample(build_facts(model, load_split(DEMO_SPLIT)))
    log.info("demo: %d customers from %s", len(demo), DEMO_SPLIT)
    out["demo"] = (demo, recommend_many(demo, clients["demo"], workers=workers))
    return out


# --- Protocol: log of the runs on the test sample -------------------------------------------


def choose_clients(replay, live=None, final: bool = False) -> dict:
    """Which client answers each sample: only dev may ask Claude, unless the run is final."""
    asked = {"dev", *FINAL} if final else {"dev"}
    return {name: live if live is not None and name in asked else replay for name in COLUMNS}


def read_runs(path: Path = RUNS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def check_prompt_is_frozen(runs: Sequence[dict], second_look: bool) -> None:
    """The test sample is answered with one prompt version, unless a second look is declared."""
    first = runs[0]["prompt_version"] if runs else PROMPT_VERSION
    if first != PROMPT_VERSION and not second_look:
        raise SystemExit(
            f"The test sample was first answered with {first}; answering it with "
            f"{PROMPT_VERSION} is a second look at the test: pass --second-look and say why."
        )


def _commit() -> str:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    return git("rev-parse", "--short", "HEAD") + (
        " + uncommitted" if git("status", "--porcelain") else ""
    )


def run_record(results: dict, note: str, second_look: bool, started: str) -> dict:
    keep = ("accepted on the first answer", "accepted after one retry", "template: still rejected")
    keep += ("template: no LLM answer", "choice between two calls: same as the rule")

    def short(name: str) -> dict:
        summary = summarize(*results[name])
        broken = sum(v for k, v in summary.items() if k.startswith("first answers breaking"))
        return {**{k: summary[k] for k in keep}, "first answers breaking a rule": broken}

    return {
        "started": started,
        "commit": _commit(),
        "prompt_version": PROMPT_VERSION,
        "model": DEFAULT_MODEL,
        "control_model": CONTROL_MODEL,
        "effort": DEFAULT_EFFORT,
        "context": GENERATION_CONTEXT,
        "second_look": second_look,
        "note": note,
        "eval": short("eval"),
        "control": short("control"),
    }


def rate_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval of a rate when k events were seen in n trials."""
    alpha = 1 - level
    low = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    high = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return low, high


def _broken(recs: Sequence[Recommendation]) -> int:
    return sum(bool(r.first_violations) for r in recs)


def _rate_sentence(name: str, recs: Sequence[Recommendation]) -> str:
    k, n = _broken(recs), len(recs)
    low, high = rate_interval(k, n)
    return f"{name}: {k} of {n} first answers broke a rule (95% interval {low:.1%} to {high:.1%})"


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


def _runs_table(runs: Sequence[dict]) -> str:
    if not runs:
        return "No final run yet."
    rows = [
        {
            "started": r["started"],
            "commit": r["commit"],
            "prompt": r["prompt_version"],
            "context": r["context"],
            "eval: accepted first": r["eval"]["accepted on the first answer"],
            "eval: rules broken": r["eval"]["first answers breaking a rule"],
            "control: rules broken": (
                r["control"]["first answers breaking a rule"] if r["control"] else "not run"
            ),
            "note": r["note"],
        }
        for r in runs
    ]
    return to_markdown(pd.DataFrame(rows))


def render_report(
    results: dict, cache_size: int, model: str, effort: str, runs: Sequence[dict] = ()
) -> str:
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
    n_eval = len(eval_facts)
    group_sizes = Counter(group_of(f) for f in eval_facts)
    smallest = min(group_sizes.values())
    rates = "; ".join(
        _rate_sentence(name, results[name][1]) for name in ("eval", "control", "demo")
    )
    broken_kinds = sorted(
        {
            t
            for name in COLUMNS
            for r in results[name][1]
            for t in violation_types(r.first_violations)
        }
    )
    kinds = ", ".join(f"`{t}`" for t in broken_kinds) or "none"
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
  `{effort}`, prompt `{PROMPT_VERSION}`. {cache_size} answers in the cache. Besides our
  prompts, the model receives only what Claude Code adds by itself (the account's email
  address): user settings and CLAUDE.md files are left out.
- **Guardrails.** JSON schema (the action and the cited factors are restricted to the allowed
  values), no discount or other concession, no number missing from the fact sheet, length
  limits, at least one risk-raising factor cited. A rejected answer is asked again once with
  the list of problems, then replaced by a template built from the facts.
- **Samples.** `dev`: {len(results["dev"][0])} validation customers, the only ones asked while
  writing the prompt. `eval`: {n_eval} test customers answered with the frozen prompt, the
  same number per kind of brief (calls are oversampled on purpose: most test customers who
  reach the LLM get an email). `control`: the same eval customers answered by a smaller
  model, `{CONTROL_MODEL}`. It was added after the eval numbers were read, because no
  guardrail had fired; it checks the guardrails and chooses nothing (not the model either).
  `demo`: the {len(results["demo"][0])} scoring-cutoff customers with the highest expected
  gain of a call ({DEMO_SIZES["call"]} calls, {DEMO_SIZES["email"]} emails), shown first in the
  app.

## Results

{to_markdown(table)}

Rates, not just counts: {rates}. A group of {smallest} customers with no broken rule only
says its rate is below {rate_interval(0, smallest)[1]:.0%}.

The rule used for comparison: a service recovery call when a cancellation feature is among
the factors raising the risk, the segment's call otherwise. It only applies to customers
allowed two calls. Disagreeing with it is not an error in itself: the cases are listed below.

### Answers rejected at first (eval)

{chr(10).join(rejected) or "None."}

### Answers rejected at first (control, {CONTROL_MODEL})

{chr(10).join(control_rejected) or "None."}

### Choices different from the rule (eval)

{chr(10).join(disagreements) or "None."}

## Runs on the test sample

Every final run (`--live --final`) is logged in `llm_cache/eval_runs.json`; answers that
no run uses any more are moved to `llm_cache/stale.jsonl`, not deleted.

{_runs_table(runs)}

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

- Rules broken by real first answers: {kinds}; one retry fixed every one. The other rules
  (no discount, no invented number, right factor and effect) were never broken by a real
  answer: with the action and the factors restricted by the schema they are easy to follow,
  and the guardrails' ability to catch them is shown by the unit tests, with fabricated
  answers.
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
    parser.add_argument("--live", action="store_true", help="ask Claude for missing dev answers")
    parser.add_argument("--final", action="store_true", help="with --live: eval, control, demo")
    parser.add_argument("--second-look", action="store_true", help="new prompt on the test")
    parser.add_argument("--note", default="", help="why this final run (logged)")
    parser.add_argument("--workers", type=int, default=4, help="parallel Claude Code calls")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)
    if args.final and not args.live:
        parser.error("--final needs --live")
    runs = read_runs()
    started = datetime.now().isoformat(timespec="seconds")
    if args.final:
        check_prompt_is_frozen(runs, args.second_look)

    model = joblib.load(MODEL_PATH)
    cache = ResponseCache(config.LLM_CACHE_PATH)
    replay = CachedClient(cache)
    live = CachedClient(cache, live=ClaudeCodeClient()) if args.live else None
    clients = choose_clients(replay, live, args.final)
    try:
        results = run_samples(model, clients, workers=args.workers if args.live else 1)
    except BaseException:
        if args.live:
            cache.save()  # keep the answers already obtained
        raise
    if args.final:
        used = replay.used | live.used
        archived = cache.archive_unused(used, STALE_PATH)  # only after a complete run
        runs.append(run_record(results, args.note, args.second_look, started))
        RUNS_PATH.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", "utf-8")
        log.info("Archived %d unused answers in %s", archived, STALE_PATH)
    if args.live:
        cache.save()
        log.info("Cache: %d answers in %s", len(cache), cache.path)
    args.report.write_text(
        render_report(results, len(cache), DEFAULT_MODEL, DEFAULT_EFFORT, runs), encoding="utf-8"
    )
    log.info("Report: %s", args.report)
    for name in COLUMNS:
        print(name, json.dumps(summarize(*results[name]), indent=1))


if __name__ == "__main__":
    main()
