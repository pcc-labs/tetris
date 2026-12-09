"""Models you serve yourself as benchmark arms — `selfhost/<model id>`.

Any server that speaks OpenAI chat completions will do: vLLM on a rented GPU
node, reached directly or through an SSH tunnel. The id after the prefix goes
out verbatim and must be the name the server lists under /models.

    TETRIS_SELFHOST_URL   base URL including /v1, e.g. http://127.0.0.1:8000/v1
    TETRIS_SELFHOST_KEY   bearer token, if the server was started with one
    TETRIS_SELFHOST_OFF   JSON merged into the request when effort is "off"

How thinking is switched off differs by server and by chat template, so it is
configuration, not code. The default is vLLM's switch for templates that take
`enable_thinking`. Measure it on the node before a game: a reply with reasoning
tokens or a multi-second latency means the default did not take.
"""

import json
import os
import urllib.error
import urllib.request

from tetris_agent.hyperbolic_policy import HyperbolicPolicy
from tetris_agent.pricing import SELFHOST_PREFIX

URL_VAR = "TETRIS_SELFHOST_URL"
KEY_VAR = "TETRIS_SELFHOST_KEY"
OFF_VAR = "TETRIS_SELFHOST_OFF"
DEFAULT_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def base_url() -> str:
    return os.environ.get(URL_VAR, "").strip().rstrip("/")


def off_fields() -> dict:
    raw = os.environ.get(OFF_VAR, "").strip()
    return json.loads(raw) if raw else dict(DEFAULT_OFF)


def _headers() -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "tetris-agent"}
    key = os.environ.get(KEY_VAR, "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _post(url: str, body: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_headers())
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def served_models(timeout_s: float = 10.0) -> list[str]:
    request = urllib.request.Request(f"{base_url()}/models", headers=_headers())
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return [m.get("id", "") for m in json.loads(response.read()).get("data", [])]


def preflight(models: list[str]) -> str | None:
    """Why these arms cannot run, or None. Costs one GET, no tokens."""
    if not base_url():
        return f"{URL_VAR} is not set (the server's base URL including /v1)"
    try:
        off_fields()
    except ValueError as exc:
        return f"{OFF_VAR} is not valid JSON: {exc}"
    try:
        served = served_models()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return f"no answer from {base_url()}/models: {exc}"
    missing = [m for m in models if m.removeprefix(SELFHOST_PREFIX) not in served]
    if missing:
        return f"{', '.join(missing)} not served at {base_url()} (it lists: {', '.join(served) or 'nothing'})"
    return None


class SelfHostPolicy(HyperbolicPolicy):
    prefix = SELFHOST_PREFIX

    def __init__(self, *args, post=None, **kwargs):
        super().__init__(*args, post=post or _post, **kwargs)
        self.base_url = base_url()

    def _effort_fields(self, effort: str | None) -> dict:
        if effort == "off":
            return off_fields()
        return {"reasoning_effort": effort} if effort else {}
