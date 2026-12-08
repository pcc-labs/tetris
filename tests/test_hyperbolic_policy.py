import urllib.error

import numpy as np
import pytest

from tetris_agent import pricing
from tetris_agent.hyperbolic_policy import HyperbolicPolicy

MODEL = "hyperbolic/test/model"


@pytest.fixture(autouse=True)
def priced(monkeypatch):
    monkeypatch.setitem(pricing.MODELS, MODEL, pricing.ModelSpec(MODEL, 1.0, 2.0, False, 0))


def reply(content, prompt=100, completion=20):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class FakePost:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, body, timeout_s):
        self.calls.append((url, body, timeout_s))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def empty_board():
    return np.zeros((18, 10), dtype=bool)


def policy(replies, **kwargs):
    return HyperbolicPolicy(model=MODEL, post=FakePost(replies), **kwargs)


def test_answer_becomes_a_placement_and_the_bill_is_counted():
    p = policy([reply('{"rotation": 0, "col": 3, "reason": "flat spot"}')])
    placement = p.plan(empty_board(), "O", "I", turn=1)
    assert (placement.rotation, placement.col) == (0, 3)
    stats = p.stats()
    assert stats["decisions"] == 1 and stats["input_tokens"] == 100 and stats["output_tokens"] == 20
    assert stats["cost_usd"] == pytest.approx(100 * 1e-6 + 20 * 2e-6)


def test_request_carries_the_remote_id_the_system_prompt_and_the_format_tail():
    p = policy([reply('{"rotation": 0, "col": 3}')])
    p.plan(empty_board(), "O", "I", turn=1)
    url, body, _ = p.post.calls[0]
    assert url.endswith("/chat/completions")
    assert body["model"] == "test/model"
    assert body["messages"][0] == {"role": "system", "content": p.system_prompt}
    assert body["messages"][-1]["content"].endswith("nothing else.")
    assert "reasoning_effort" not in body  # the spec says this model takes no effort


def test_inline_thinking_and_fences_do_not_hide_the_answer():
    p = policy([reply('<think>maybe {"rotation": 1, "col": 9}?</think>\n```json\n{"rotation": 0, "col": 4}\n```')])
    assert p.plan(empty_board(), "O", "I", turn=1).col == 4
    assert p.usage["parse_failures"] == 0


def test_http_failure_is_an_api_error_and_the_arm_plays_on():
    p = policy([urllib.error.URLError("connection refused")])
    placement = p.plan(empty_board(), "O", "I", turn=1)
    assert placement is not None and p.last_fallback
    assert p.usage["api_errors"] == 1 and p.usage["decisions"] == 0


def test_prose_without_json_is_a_parse_failure():
    p = policy([reply("I would put it on the left.")])
    p.plan(empty_board(), "O", "I", turn=1)
    assert p.usage["parse_failures"] == 1


def test_unpriced_hyperbolic_model_is_refused_rather_than_run_free():
    with pytest.raises(KeyError, match="no rate on file"):
        pricing.spec("hyperbolic/some/unlisted-model")


def test_benchmark_builds_a_hyperbolic_policy_for_the_prefix():
    from tetris_agent.benchmark import Arm, build_policy

    assert isinstance(build_policy(Arm(policy="model", model=MODEL, harness="features")), HyperbolicPolicy)


def test_cached_prompt_tokens_are_counted_apart_from_fresh_input():
    answer = reply('{"rotation": 0, "col": 3}', prompt=100)
    answer["usage"]["prompt_tokens_details"] = {"cached_tokens": 60}
    p = policy([answer])
    p.plan(empty_board(), "O", "I", turn=1)
    assert p.usage["input_tokens"] == 40 and p.usage["cache_read_tokens"] == 60


def test_off_is_sent_as_the_value_that_actually_stops_each_model_thinking(monkeypatch):
    for model, wire in (("hyperbolic/kimi-k3", "none"), ("hyperbolic/glm-5.3-flash", "low")):
        p = HyperbolicPolicy(model=model, effort="off", post=FakePost([reply('{"rotation": 0, "col": 3}')]))
        p.plan(empty_board(), "O", "I", turn=1)
        assert p.post.calls[0][1]["reasoning_effort"] == wire
        assert p.name.endswith("/off")


def test_the_deadline_controller_never_steps_a_hyperbolic_arm_between_levels():
    p = HyperbolicPolicy(model="hyperbolic/kimi-k3", effort="high", post=FakePost([]))
    assert p._effort_ladder() == ["high"]
