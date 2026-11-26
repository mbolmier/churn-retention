"""Retention layer: action rule, fact sheet, guardrails, retry, template and cache (D-022 to D-024).

No test calls a real model: a fake client returns prepared answers.
"""

import json
import subprocess

import pytest
from test_explain import fitted  # noqa: F401  (fixture: a small fitted model and test rows)

from churn import config, llm, retention
from churn.llm import CachedClient, CacheMiss, ClaudeCodeClient, LLMError, LLMResponse
from churn.modeling import LABEL
from churn.retention import NOT_AVAILABLE, CustomerFacts, Factor, check_answer, violation_types

THRESHOLD = 0.37


def make_facts(allowed=("reactivation_call", "service_recovery_call"), **changes) -> CustomerFacts:
    base = {
        "customer_id": 12345,
        "cutoff_date": "2011-09-01",
        "one_time_buyer": False,
        "country": "United Kingdom",
        "churn_probability": 0.62,
        "value_90d": 1234.0,
        "call_gain": 25.9,
        "allowed": allowed,
        "raising": (
            Factor("recency_days", "days since last purchase", "45"),
            Factor("cancellation_rate_180d", "cancelled / bought, last 180 days", "35%"),
            Factor("overdue_ratio", "days since last purchase / usual gap", NOT_AVAILABLE),
        ),
        "lowering": (Factor("sales_180d", "revenue, last 180 days (GBP)", "£2,468"),),
        "season_effect": -0.4,
    }
    return CustomerFacts(**{**base, **changes})


def good_answer(**changes) -> dict:
    answer = {
        "action": "service_recovery_call",
        "headline": "Call to understand why 35% of recent orders were cancelled.",
        "reasons": [
            {
                "factor": "cancellation_rate_180d",
                "effect": "raises risk",
                "explanation": "35% of what they bought in 180 days was cancelled.",
            },
            {
                "factor": "recency_days",
                "effect": "raises risk",
                "explanation": "No order for 45 days.",
            },
        ],
        "talking_points": [
            "Ask what went wrong with the cancelled orders.",
            "Agree on how to make the next order go smoothly.",
        ],
    }
    return {**answer, **changes}


class FakeClient:
    """Returns the prepared answers in order and records the requests."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMResponse(text, request.model)


# --- Action rule (D-022) ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proba", "gain", "one_time", "cancellations", "expected"),
    [
        (0.8, 30.0, False, 0, ("reactivation_call",)),
        (0.8, 30.0, True, 0, ("second_order_call",)),
        (0.8, 30.0, False, 2, ("reactivation_call", "service_recovery_call")),
        (0.8, -5.0, False, 2, ("reorder_reminder_email",)),
        (0.37, -5.0, True, 0, ("reorder_reminder_email",)),
        (0.36, -5.0, False, 0, ("no_action",)),
    ],
)
def test_allowed_actions_follow_the_gain_rule(proba, gain, one_time, cancellations, expected):
    assert retention.allowed_actions(proba, gain, one_time, cancellations, THRESHOLD) == expected


def test_reference_rule_prefers_service_recovery_only_when_cancellations_drive_the_risk():
    assert retention.reference_action(make_facts()) == "service_recovery_call"
    calm = make_facts(raising=(Factor("recency_days", "days since last purchase", "45"),))
    assert retention.reference_action(calm) == "reactivation_call"


# --- Fact sheet --------------------------------------------------------------------------------


def _with_business_columns(test):
    return test.assign(net_sales_90d=test["sales_90d"] * 0.9)


def test_fact_sheet_never_depends_on_the_label(fitted):  # noqa: F811
    model, test = fitted
    test = _with_business_columns(test)
    flipped = test.assign(**{LABEL: 1 - test[LABEL]})
    prompts = [retention.user_prompt(f) for f in retention.build_facts(model, test)]
    assert prompts == [retention.user_prompt(f) for f in retention.build_facts(model, flipped)]
    assert all(LABEL not in p for p in prompts)


def test_fact_sheet_lists_the_customer_factors_without_the_season(fitted):  # noqa: F811
    model, test = fitted
    facts = retention.build_facts(model, _with_business_columns(test))
    assert len(facts) == len(test)
    for f in facts:
        assert len(f.raising) <= 3 and len(f.lowering) <= 3
        assert "cutoff_month" not in f.factor_names
        assert f.allowed == retention.allowed_actions(
            f.churn_probability,
            f.call_gain,
            f.one_time_buyer,
            float(
                test.loc[test["customer_id"] == f.customer_id, "n_cancelled_invoices_180d"].iloc[0]
            ),
            model.threshold,
        )


def test_values_are_formatted_for_reading():
    assert retention.format_value("sales_90d", 1234.4) == "£1,234"
    assert retention.format_value("cancellation_rate_180d", 0.354) == "35%"
    assert retention.format_value("is_uk", 1.0) == "yes"
    assert retention.format_value("overdue_ratio", 2.345) == "2.3"
    assert retention.format_value("overdue_ratio", float("nan")).startswith("not available")
    assert retention.money(0.4) == "£0.40"  # a positive gain never reads £0
    assert retention.money(-12.0) == "-£12"
    assert retention.money(-8.5) == "-£8.50"


# --- Guardrails (D-024) -------------------------------------------------------------------------


def test_a_faithful_answer_passes():
    answer, violations = check_answer(json.dumps(good_answer()), make_facts())
    assert violations == [] and answer["action"] == "service_recovery_call"


def test_the_cutoff_date_is_not_a_source_of_numbers():
    # 2011-09-01 contains a 9 and a 1: neither may be written as a fact.
    _, violations = check_answer(json.dumps(good_answer(headline="Ordered 9 times.")), make_facts())
    assert "invented_number" in violation_types(violations)


def test_numbers_are_matched_whatever_the_thousands_separator():
    text = good_answer(headline="Revenue of £2468 over 180 days is worth protecting.")
    assert check_answer(json.dumps(text), make_facts())[1] == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"headline": "They ordered 3 times last year."}, "invented_number"),
        ({"headline": "Their usual gap is 12 days."}, "invented_number"),
        ({"talking_points": ["Offer a 5% discount.", "Ask about stock."]}, "concession"),
        ({"talking_points": ["Mention free shipping.", "Ask about stock."]}, "concession"),
        ({"talking_points": ["Give them 10% off.", "Ask about stock."]}, "concession"),
        ({"action": "reorder_reminder_email"}, "action_not_allowed"),
        (
            {
                "reasons": [
                    {"factor": "n_invoices_90d", "effect": "raises risk", "explanation": "Few."}
                ]
            },
            "unknown_factor",
        ),
        (
            {"reasons": [{"factor": "sales_180d", "effect": "lowers risk", "explanation": "Big."}]},
            "no_risk_factor",
        ),
        (
            {
                "reasons": [
                    {"factor": "recency_days", "effect": "lowers risk", "explanation": "Ok."}
                ]
            },
            "wrong_effect",
        ),
        (
            {
                "reasons": [
                    {"factor": "overdue_ratio", "effect": "raises risk", "explanation": "No gap."}
                ]
            },
            "unavailable_factor",
        ),
        ({"headline": " ".join(["word"] * 26)}, "too_long"),
        ({"talking_points": ["Only one point."]}, "schema"),
    ],
)
def test_each_broken_rule_is_caught(changes, expected):
    _, violations = check_answer(json.dumps(good_answer(**changes)), make_facts())
    assert expected in violation_types(violations)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[1, 2]",
        json.dumps({"action": "reactivation_call"}),
        json.dumps(
            good_answer(reasons=[{"factor": 1, "effect": "raises risk", "explanation": "x"}])
        ),
        json.dumps(good_answer(reasons=[{"factor": "recency_days", "explanation": "x"}])),
        json.dumps({**good_answer(), "discount": "5%"}),
    ],
)
def test_malformed_answers_are_schema_violations(text):
    answer, violations = check_answer(text, make_facts())
    assert answer is None and violation_types(violations) == ["schema"]


def test_factors_without_a_value_cannot_be_cited():
    facts = make_facts()
    reason = retention.response_schema(facts)["properties"]["reasons"]["items"]
    assert "overdue_ratio" in facts.factor_names
    assert "overdue_ratio" not in reason["properties"]["factor"]["enum"]


def test_the_template_always_passes_the_guardrails():
    cases = [
        make_facts(),
        make_facts(allowed=("second_order_call",), one_time_buyer=True),
        make_facts(allowed=("reorder_reminder_email",), call_gain=-8.5),
    ]
    for facts in cases:
        rec = retention.template_recommendation(facts)
        answer = {
            "action": rec.action,
            "headline": rec.headline,
            "reasons": list(rec.reasons),
            "talking_points": list(rec.talking_points),
        }
        assert check_answer(json.dumps(answer), facts)[1] == []


# --- Orchestration: retry, template, no LLM for low risk ---------------------------------------


def test_an_accepted_answer_is_used_as_is():
    client = FakeClient(good_answer())
    rec = retention.recommend(make_facts(), client)
    assert rec.source == "llm" and rec.action == "service_recovery_call"
    assert len(client.requests) == 1


def test_a_rejected_answer_is_asked_again_once_with_the_problems():
    client = FakeClient(good_answer(headline="Offer a 5% discount."), good_answer())
    rec = retention.recommend(make_facts(), client)
    assert rec.source == "llm_retry"
    assert violation_types(rec.first_violations) == ["concession", "invented_number"]
    retry = client.requests[1]
    assert "previous answer was rejected" in retry.user and "concession" in retry.user
    assert retry.tag["attempt"] == 2 and retry.key != client.requests[0].key


def test_two_rejected_answers_fall_back_to_the_template():
    bad = good_answer(action="reorder_reminder_email")
    rec = retention.recommend(make_facts(), FakeClient(bad, bad))
    assert rec.source == "template" and rec.action == "service_recovery_call"
    assert rec.first_violations and rec.retry_violations


def test_llm_errors_fall_back_to_the_template():
    rec = retention.recommend(make_facts(), FakeClient(LLMError("not logged in")))
    assert rec.source == "template" and "not logged in" in rec.note


def test_low_risk_customers_never_reach_the_llm():
    rec = retention.recommend(make_facts(allowed=("no_action",)), FakeClient())
    assert rec.action == "no_action" and rec.source == "rule" and rec.talking_points == ()


def test_recommend_many_keeps_the_order():
    facts = [make_facts(customer_id=i) for i in (3, 1, 2)]
    recs = retention.recommend_many(facts, FakeClient(*[good_answer()] * 3), workers=2)
    assert [r.customer_id for r in recs] == [3, 1, 2]


# --- Cache and Claude Code client (D-023) --------------------------------------------------------


def test_cache_replays_without_any_client(tmp_path):
    facts, path = make_facts(), tmp_path / "cache.jsonl"
    cache = llm.ResponseCache(path)
    CachedClient(cache, live=FakeClient(good_answer())).complete(retention.build_request(facts))
    cache.save()

    replay = CachedClient(llm.ResponseCache(path), live=None)
    rec = retention.recommend(facts, replay)
    assert rec.source == "llm" and rec.headline == good_answer()["headline"]
    entry = json.loads(path.read_text().splitlines()[0])
    assert entry["customer_id"] == 12345 and entry["attempt"] == 1
    with pytest.raises(CacheMiss):
        replay.complete(retention.build_request(make_facts(customer_id=999)))


def test_a_retry_replays_after_the_cache_is_saved_and_reloaded(tmp_path):
    # The retry prompt quotes the first answer verbatim: saving must not reorder its keys.
    facts, path = make_facts(), tmp_path / "cache.jsonl"
    cache = llm.ResponseCache(path)
    live = CachedClient(
        cache, live=FakeClient(good_answer(headline="Offer 5% off."), good_answer())
    )
    assert retention.recommend(facts, live).source == "llm_retry"
    cache.save()
    replayed = retention.recommend(facts, CachedClient(llm.ResponseCache(path)))
    assert replayed.source == "llm_retry" and replayed.headline == good_answer()["headline"]


def test_cache_key_changes_with_the_prompt_the_schema_and_the_model():
    facts = make_facts()
    base = retention.build_request(facts)
    assert retention.build_request(facts).key == base.key
    assert retention.build_request(make_facts(churn_probability=0.63)).key != base.key
    assert retention.build_request(make_facts(allowed=("reactivation_call",))).key != base.key
    assert retention.build_request(facts, model="claude-haiku-5-5").key != base.key
    effort = llm.LLMRequest(base.system, base.user, base.schema, base.model, effort="high")
    assert effort.key != base.key


def test_unused_answers_are_archived_not_deleted(tmp_path):
    cache = llm.ResponseCache(tmp_path / "cache.jsonl")
    live = CachedClient(cache, live=FakeClient(good_answer(), good_answer()))
    kept, old = (retention.build_request(make_facts(customer_id=i)) for i in (1, 2))
    live.complete(kept)
    live.complete(old)
    assert cache.archive_unused({kept.key}, tmp_path / "stale.jsonl") == 1
    assert cache.get(kept.key) and cache.get(old.key) is None
    assert llm.ResponseCache(tmp_path / "stale.jsonl").get(old.key)


def test_claude_code_client_reads_the_structured_output(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        payload = {"type": "result", "is_error": False, "structured_output": good_answer()}
        payload["usage"] = {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    response = ClaudeCodeClient().complete(retention.build_request(make_facts()))
    assert json.loads(response.text) == good_answer()
    assert response.usage["input_tokens"] == 100
    cmd, kwargs = calls[0]
    assert cmd[:2] == ["claude", "-p"] and "--json-schema" in cmd and "--bare" not in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--setting-sources=project,local" in cmd  # no user settings, no ~/.claude/CLAUDE.md
    assert cmd[cmd.index("--effort") + 1] == "low"
    assert kwargs["input"].startswith("Fact sheet:")  # the prompt goes through stdin
    assert "CLAUDECODE" not in kwargs["env"]


def test_claude_code_client_raises_when_there_is_no_structured_output(monkeypatch):
    def fake_run(cmd, **kwargs):
        payload = {"type": "result", "is_error": True, "subtype": "error", "result": "refused"}
        return subprocess.CompletedProcess(cmd, 1, json.dumps(payload), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(LLMError, match="refused"):
        ClaudeCodeClient(attempts=2).complete(retention.build_request(make_facts()))


def test_versioned_cache_is_well_formed():
    if not config.LLM_CACHE_PATH.exists():
        pytest.skip("no LLM cache yet")
    lines = config.LLM_CACHE_PATH.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    assert entries, "the cache file is empty"
    for entry in entries:
        assert {"key", "customer_id", "cutoff_date", "attempt", "model", "answer"} <= set(entry)
        assert set(entry["answer"]) == {"action", "headline", "reasons", "talking_points"}
    assert len({e["key"] for e in entries}) == len(entries)
