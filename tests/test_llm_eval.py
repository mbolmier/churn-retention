"""Protocol of the LLM evaluation (D-024): what may ask Claude, and the frozen prompt."""

import pytest

from churn import llm_eval
from churn.retention import PROMPT_VERSION


def test_a_live_run_asks_claude_for_the_dev_sample_only():
    replay, live = object(), object()
    clients = llm_eval.choose_clients(replay, live)
    assert clients["dev"] is live
    assert all(clients[name] is replay for name in ("eval", "control", "demo"))
    final = llm_eval.choose_clients(replay, live, final=True)
    assert all(client is live for client in final.values())
    assert all(c is replay for c in llm_eval.choose_clients(replay).values())


def test_a_new_prompt_on_the_test_sample_needs_a_declared_second_look():
    llm_eval.check_prompt_is_frozen([], second_look=False)
    llm_eval.check_prompt_is_frozen([{"prompt_version": PROMPT_VERSION}], second_look=False)
    older = [{"prompt_version": "retention-v0"}]
    with pytest.raises(SystemExit, match="second look"):
        llm_eval.check_prompt_is_frozen(older, second_look=False)
    llm_eval.check_prompt_is_frozen(older, second_look=True)


def test_upper_bound_when_nothing_was_seen():
    assert llm_eval.upper_bound_95(50) == pytest.approx(0.058, abs=1e-3)
    assert llm_eval.upper_bound_95(12) == pytest.approx(0.221, abs=1e-3)
