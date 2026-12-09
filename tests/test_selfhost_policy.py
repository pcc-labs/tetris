import json

from tetris_agent import selfhost_policy
from tetris_agent.pricing import spec
from tetris_agent.selfhost_policy import SelfHostPolicy


def _reply(text):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}


def _policy(monkeypatch, calls, effort="off"):
    monkeypatch.setenv(selfhost_policy.URL_VAR, "http://127.0.0.1:8000/v1/")

    def post(url, body, timeout):
        calls.append((url, body))
        return _reply('{"rotation": 1, "col": 3, "reason": "flat"}')

    return SelfHostPolicy("selfhost/deepseek-ai/DeepSeek-V4-Flash", effort=effort, post=post, fixed_effort=True)


def test_calls_the_configured_server_with_the_bare_model_id(monkeypatch):
    calls = []
    policy = _policy(monkeypatch, calls)
    answer = policy._call([{"role": "user", "content": "board"}])
    url, body = calls[0]
    assert url == "http://127.0.0.1:8000/v1/chat/completions"
    assert body["model"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert answer == {"rotation": 1, "col": 3, "reason": "flat"}


def test_off_sends_the_default_switch_and_no_reasoning_effort(monkeypatch):
    calls = []
    _policy(monkeypatch, calls)._call([{"role": "user", "content": "board"}])
    body = calls[0][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body


def test_off_fields_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(selfhost_policy.OFF_VAR, json.dumps({"reasoning_effort": "none"}))
    calls = []
    _policy(monkeypatch, calls)._call([{"role": "user", "content": "board"}])
    assert calls[0][1]["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in calls[0][1]


def test_preflight_names_what_is_missing(monkeypatch):
    monkeypatch.delenv(selfhost_policy.URL_VAR, raising=False)
    assert selfhost_policy.URL_VAR in selfhost_policy.preflight(["selfhost/x"])
    monkeypatch.setenv(selfhost_policy.URL_VAR, "http://127.0.0.1:8000/v1")
    monkeypatch.setattr(selfhost_policy, "served_models", lambda: ["other"])
    assert "not served" in selfhost_policy.preflight(["selfhost/x"])
    assert selfhost_policy.preflight(["selfhost/other"]) is None


def test_tokens_are_free_because_the_node_bills_by_the_hour():
    row = spec("selfhost/anything")
    assert (row.input_per_mtok, row.output_per_mtok) == (0.0, 0.0)
