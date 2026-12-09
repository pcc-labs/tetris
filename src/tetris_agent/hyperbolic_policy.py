"""Hyperbolic-served models as benchmark arms — `hyperbolic/<model id>`.

Hyperbolic speaks the OpenAI chat-completions shape, so this is one HTTPS call
per piece with no SDK: the model id after the prefix goes out verbatim
(`hyperbolic/glm-5.3-flash` asks for `glm-5.3-flash`). The key is
read from HYPERBOLIC_API_KEY; `uv run --env-file .env ...` is how it gets there.

No schema enforcement is asked of the endpoint — support varies by model — so
the format contract is the same prompt tail the pi arms use, and the answer is
read as the first JSON object in the reply.
"""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from tetris_agent.model_policy import MAX_TOKENS, LLMPlacementPolicy
from tetris_agent.pi_policy import PI_PROMPT_SUFFIX, _extract_json
from tetris_agent.policy import Genome
from tetris_agent.pricing import HYPERBOLIC_PREFIX

logger = logging.getLogger(__name__)

API_KEY_VAR = "HYPERBOLIC_API_KEY"
API_KEY_CONSOLE_URL = "https://app.hyperbolic.ai/settings/api-keys"
BASE_URL = os.environ.get("HYPERBOLIC_BASE_URL", "https://api.hyperbolic.ai/inference/v1").rstrip("/")
DEFAULT_TIMEOUT_S = 120.0

# What turns a model's thinking off, as `reasoning_effort`. Measured 2026-12-08
# on real placement prompts: "none" answers in 1-2 s with zero reasoning tokens
# on every model but the two GLMs. glm-5.3 rejects it (400) and glm-5.3-flash
# ignores it; for those "low" is the floor (8 of 8 calls under 3 s on each).
# "minimal" is not: glm-5.3-flash still deliberated 10-40 s on 8 of 8 calls.
# Left at its default every model here deliberates 15-35 s a move, longer than
# a piece takes to land. The levels in between are honoured unevenly (several
# models think just as long at "low" as at "high"), so they are sent verbatim
# and the deadline controller is never allowed to step between them.
EFFORT_OFF = "none"
EFFORT_OFF_BY_MODEL = {"glm-5.3": "low", "glm-5.3-flash": "low"}

# Reasoning models served raw put their deliberation inline; a brace in there
# must not be read as the answer.
_THINK = re.compile(r"<think>.*?</think>", re.S)


def api_key() -> str:
    return os.environ.get(API_KEY_VAR, "").strip()


def is_configured() -> bool:
    return bool(api_key())


def _post(url: str, body: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
            "User-Agent": "tetris-agent",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def list_models(timeout_s: float = 10.0) -> list[dict]:
    """What the key can call, as the endpoint describes it."""
    request = urllib.request.Request(
        f"{BASE_URL}/models", headers={"Authorization": f"Bearer {api_key()}", "User-Agent": "tetris-agent"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read()).get("data", [])


class HyperbolicPolicy(LLMPlacementPolicy):
    prefix = HYPERBOLIC_PREFIX

    def __init__(
        self,
        model: str,
        harness: str = "features",
        effort: str | None = None,
        post: Callable[[str, dict, float], dict] | None = None,
        max_tokens: int = MAX_TOKENS,
        exemplar_block: str = "",
        clock=time.monotonic,
        genome: Genome | None = None,
        fixed_effort: bool = False,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        super().__init__(
            model,
            harness,
            effort,
            max_tokens,
            exemplar_block,
            clock=clock,
            genome=genome,
            fixed_effort=fixed_effort,
        )
        self.remote_model = model.removeprefix(self.prefix)
        self.post = post or _post
        self.timeout_s = timeout_s
        self.base_url = BASE_URL

    def _body(self, messages: list[dict]) -> dict:
        tail = dict(messages[-1], content=messages[-1]["content"] + PI_PROMPT_SUFFIX)
        body = {
            "model": self.remote_model,
            "messages": [{"role": "system", "content": self.system_prompt}, *messages[:-1], tail],
            "max_tokens": self.max_tokens,
        }
        body.update(self._effort_fields(self._choose_effort()))
        return body

    def _effort_fields(self, effort: str | None) -> dict:
        if effort == "off":
            effort = EFFORT_OFF_BY_MODEL.get(self.remote_model, EFFORT_OFF)
        return {"reasoning_effort": effort} if effort else {}

    def _effort_ladder(self) -> list[str] | None:
        # One rung: the configured level is the level, "off" included.
        return [self.effort] if self.effort else None

    def _call(self, messages: list[dict]) -> dict | None:
        # Under a live deadline one slow call must not blank a dozen pieces.
        timeout = self.timeout_s
        if self.deadline_s is not None:
            timeout = min(timeout, max(15.0, 2 * self.deadline_s))
        started = self._clock()
        try:
            response = self.post(f"{self.base_url}/chat/completions", self._body(messages), timeout)
            message = response["choices"][0]["message"]
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            detail = exc.read().decode(errors="replace")[:300] if isinstance(exc, urllib.error.HTTPError) else ""
            logger.warning("%sdecision call failed for %s: %s %s", self.prefix, self.remote_model, exc, detail)
            self.usage["api_errors"] += 1
            self.usage["latency_ms_total"] += (self._clock() - started) * 1000
            return None
        gen_s = self._clock() - started
        self.usage["latency_ms_total"] += gen_s * 1000
        self.usage["gen_ms_total"] += gen_s * 1000
        self.usage["decisions"] += 1
        self._ema_latency_s = gen_s if self._ema_latency_s is None else 0.5 * gen_s + 0.5 * self._ema_latency_s

        usage = response.get("usage") or {}
        out = usage.get("completion_tokens", 0) or 0
        # cached_tokens is a subset of prompt_tokens here; pricing wants them apart.
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        self.usage["input_tokens"] += max((usage.get("prompt_tokens", 0) or 0) - cached, 0)
        self.usage["cache_read_tokens"] += cached
        self.usage["output_tokens"] += out
        # A subset of completion_tokens, like Anthropic's — never billed twice.
        self.usage["thinking_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        self.last_output_tokens = out

        text = _THINK.sub("", message.get("content") or "")
        answer = _extract_json(text)
        try:
            return {
                "rotation": int(answer["rotation"]),
                "col": int(answer["col"]),
                "reason": str(answer.get("reason", "")),
            }
        except (KeyError, TypeError, ValueError):
            self.usage["parse_failures"] += 1
            return None
