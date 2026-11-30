"""Protocol of the LLM evaluation (D-024): what may ask the LLM, and the frozen prompt."""

import pytest

from churn import llm_eval
from churn.retention import PROMPT_VERSION


def test_a_live_run_asks_the_llm_for_the_dev_sample_only():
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


def test_exact_rate_interval():
    low, high = llm_eval.rate_interval(0, 50)
    assert low == 0 and high == pytest.approx(1 - 0.025 ** (1 / 50))
    low, high = llm_eval.rate_interval(2, 50)
    assert low == pytest.approx(0.0049, abs=1e-4) and high == pytest.approx(0.1371, abs=1e-4)
    assert llm_eval.rate_interval(50, 50)[1] == 1.0
