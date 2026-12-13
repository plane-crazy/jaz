"""Direct mode: one plain chat completion per step, the file taken from a fenced block.

Small and local models do poorly inside JAZ's agent REPL (they try to import, compile and
test there, mangle backslashes in non-raw strings, and rarely ``return``). Direct mode skips
the REPL: one chat message asks for the file in a single fenced ```python block, and
:func:`extract_code` pulls it out tolerantly.
"""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING, Any

from ..exceptions import BudgetPoolExhaustedError
from ..llm import BaseLLM, LLMResponse, ModelInfo, RetryPolicy
from . import _prompts

if TYPE_CHECKING:
    from collections.abc import Mapping

_FENCE = re.compile(
    r"^[ \t]*```[ \t]*([\w+.-]*)[^\n]*\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_PY_TAGS = {"python", "py", "python3", "py3"}


class NoCodeError(ValueError):
    """The model's reply held no usable code."""


class RefusalError(NoCodeError):
    """The model declined the request in prose instead of writing code."""


class TruncatedReplyError(NoCodeError):
    """No usable code, and the reply was cut off at the output token limit
    (``finish_reason="length"``)."""


def _code_lines(code: str) -> int:
    return sum(
        1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    )


def _compiles(code: str) -> bool:
    try:
        compile(code, "<reply>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    return True


def _strip_prose(text: str) -> str:
    """Drop leading prose lines from an unfenced reply until the rest compiles."""
    lines = text.splitlines()
    for i in range(min(len(lines), 25)):
        rest = "\n".join(lines[i:]).strip()
        if rest and _compiles(rest):
            return rest
    return text.strip()


# A reply that declines: "I'm sorry, but I can't ...", "I cannot complete ...", "As an AI ...".
# Apostrophes may be straight or curly.
_REFUSAL = re.compile(
    r"^\W*(?:"
    r"(?:i\s*['\u2019]?\s*m|i am)\s+(?:sorry|afraid|unable)"
    r"|sorry\b"
    r"|i\s+(?:can\s*not|cannot|can\s*['\u2019]\s*t|won\s*['\u2019]?\s*t|will\s+not|"
    r"am\s+(?:not\s+able|unable))"
    r"|unfortunately,?\s+i\b"
    r"|as\s+an?\s+(?:ai|artificial\s+intelligence|language\s+model)\b"
    r")",
    re.IGNORECASE,
)
#: Unfenced text that looks like Python: a statement keyword, an assignment, a call, a
#: decorator, or a ``#`` comment. Its absence in a short reply means plain prose.
_PY_STRUCTURE = re.compile(
    r"^\s*(?:import|from|def|class|if|for|while|with|try|except|finally|return|print|raise|"
    r"async|await|pass|break|continue|yield|assert|del|global|nonlocal|@|#)\b"
    r'|^\s*[\w.\[\]"\']+\s*(?:=|\+=|-=|\*=|/=)\s*\S'
    r"|^\s*[\w.]+\(.*\)\s*$"
    r"|^\s*#!",
    re.MULTILINE,
)
_PROSE_MAX_LINES = 12


def is_refusal(text: str) -> bool:
    """Whether an unfenced reply reads as a refusal rather than as code."""
    return _REFUSAL.search(text.strip()) is not None


def _plain_prose(text: str) -> bool:
    """Short unfenced text that does not compile and shows no Python structure at all."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return 0 < len(lines) <= _PROSE_MAX_LINES and not _PY_STRUCTURE.search(text)


def extract_code(reply: str) -> str:
    """The Python source in a model reply.

    Takes the largest fenced block tagged ``python``/``py``; failing that the largest
    untagged block; failing that any fenced block (a ```text block is better than nothing
    only if it is all there is); an unterminated final fence counts (a reply cut off at the
    token limit). With no fence at all the whole reply is used, minus leading prose lines if
    that makes it compile. Raises :class:`NoCodeError` on an empty result.
    """
    blocks = [(lang.lower(), body.strip("\n")) for lang, body in _FENCE.findall(reply)]
    blocks = [(lang, body) for lang, body in blocks if body.strip()]
    chosen = ""
    for accept in (
        lambda lang: lang in _PY_TAGS,
        lambda lang: lang == "",
        lambda lang: True,
    ):
        pool = [body for lang, body in blocks if accept(lang)]
        if pool:
            chosen = max(pool, key=lambda b: (_code_lines(b), len(b)))
            if len(pool) > 1 and not _compiles(chosen):
                # A file split over several blocks ("imports", then "main"): the largest
                # block alone is broken, but the blocks in order may make one file.
                joined = "\n\n".join(pool)
                if _compiles(joined):
                    chosen = joined
            break
    if not chosen:
        chosen = _strip_prose(reply) if "```" not in reply else ""
    if not chosen.strip():
        raise NoCodeError("the model's reply contained no code")
    if "```" not in reply and not _compiles(chosen):
        # Unfenced text that is not Python: a refusal, or short prose with no code in it,
        # must not be written out as a .py file. Unfenced Python with a syntax error still
        # goes on to the syntax check, as before.
        if is_refusal(chosen):
            raise RefusalError(
                "the model refused the request instead of writing code: "
                + _clip_reply(chosen)
            )
        if _plain_prose(chosen):
            raise NoCodeError(
                "the model's reply contained no code, only prose: "
                + _clip_reply(chosen)
            )
    return chosen.rstrip() + "\n"


def _clip_reply(text: str, limit: int = 200) -> str:
    one = " ".join(text.split())
    return repr(one if len(one) <= limit else one[: limit - 3] + "...")


def is_empty_tests(code: str) -> bool:
    """Whether ``code`` is only comments (the ``# no new tests`` answer)."""
    return _code_lines(code) == 0


def render_messages(kind: str, inputs: Mapping[str, object]) -> list[dict[str, str]]:
    """The chat messages for one direct step: the task text, then each input as a section."""
    parts = [_prompts.TASKS[kind]]
    for name, value in inputs.items():
        if value is None:
            continue
        text = str(value).rstrip()
        parts.append(f"## `{name}`\n\n{text if text else '(empty)'}")
    parts.append(_prompts.DIRECT_RULES)
    system = (
        "You are a careful senior Python engineer. You write complete, correct files and "
        "answer in the exact format requested."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


class Meter(BaseLLM):
    """Wraps a backend to count its calls and cost across agent and direct steps.

    Lets one budget cover both modes: each agent step gets a ``BudgetPool`` of what is left,
    and direct steps check it before each call. Shared state, so ``deepcopy`` returns self
    (``ConfigOverride`` deep-copies the config it derives).
    """

    def __init__(
        self,
        inner: BaseLLM,
        *,
        calls_budget: int | None = None,
        cost_budget: float | None = None,
        shared_with: Meter | None = None,
    ) -> None:
        super().__init__(retry_policy=RetryPolicy(max_retries=0))
        self.inner = inner
        #: Another backend's meter whose counters and budgets this one shares (a review
        #: model that differs from the main one still spends the same ``--max-calls``).
        self.shared_with = shared_with
        self._calls = 0
        self._cost = 0.0
        self._calls_budget = calls_budget
        self._cost_budget = cost_budget
        self.extra_message_keys = inner.extra_message_keys  # type: ignore[misc]

    @property
    def calls(self) -> int:
        return self._calls if self.shared_with is None else self.shared_with.calls

    @calls.setter
    def calls(self, value: int) -> None:
        if self.shared_with is None:
            self._calls = value
        else:
            self.shared_with.calls = value

    @property
    def cost(self) -> float:
        return self._cost if self.shared_with is None else self.shared_with.cost

    @cost.setter
    def cost(self, value: float) -> None:
        if self.shared_with is None:
            self._cost = value
        else:
            self.shared_with.cost = value

    @property
    def calls_budget(self) -> int | None:
        return (
            self._calls_budget
            if self.shared_with is None
            else self.shared_with.calls_budget
        )

    @property
    def cost_budget(self) -> float | None:
        return (
            self._cost_budget
            if self.shared_with is None
            else self.shared_with.cost_budget
        )

    def __repr__(self) -> str:
        return f"Meter({self.inner!r})"

    def __deepcopy__(self, memo: dict[int, Any]) -> Meter:
        return self

    @functools.cached_property
    def model_info(self) -> ModelInfo:
        return self.inner.model_info

    def remaining_calls(self) -> int | None:
        return None if self.calls_budget is None else self.calls_budget - self.calls

    def remaining_cost(self) -> float | None:
        return None if self.cost_budget is None else self.cost_budget - self.cost

    def exhausted(self) -> str | None:
        rc, rcost = self.remaining_calls(), self.remaining_cost()
        if rc is not None and rc <= 0:
            return f"LLM calls budget exhausted: {self.calls} calls made, budget was {self.calls_budget}"
        if rcost is not None and rcost <= 0:
            return f"LLM cost budget exhausted: ${self.cost:.4f} spent, budget was ${self.cost_budget}"
        return None

    def _tally(self, response: LLMResponse) -> LLMResponse:
        self.cost += response.cost_usd or 0.0
        return response

    def complete(self, messages: list[Any]) -> LLMResponse:
        self.calls += 1
        return self._tally(self.inner._complete_with_retry(messages))

    async def acomplete(self, messages: list[Any]) -> LLMResponse:
        self.calls += 1
        return self._tally(await self.inner._acomplete_with_retry(messages))

    def direct(self, messages: list[dict[str, str]]) -> str:
        """One budget-checked chat completion; returns the reply text."""
        return self.direct_response(messages).content or ""

    def direct_response(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Like :meth:`direct`, but returns the whole response (``extra["finish_reason"]``
        says whether the reply was cut off)."""
        reason = self.exhausted()
        if reason:
            raise BudgetPoolExhaustedError(reason)
        return self.complete(messages)


def truncation_message(response: LLMResponse) -> str:
    """The ``NoCodeError`` text for a reply cut off at the output token limit."""
    counts = []
    if response.completion_tokens is not None:
        counts.append(f"output tokens: {response.completion_tokens}")
    reasoning = response.extra.get("reasoning_tokens")
    if reasoning is not None:
        counts.append(f"reasoning tokens: {reasoning}")
    detail = f" ({', '.join(counts)})" if counts else ""
    return (
        'the model\'s reply was truncated by the max_tokens limit (finish_reason="length")'
        f"{detail} before it contained usable code"
    )


LOCAL_PREFIXES = (
    "ollama/",
    "ollama_chat/",
    "lm_studio/",
    "hosted_vllm/",
    "llamafile/",
    "vllm/",
)


def looks_local(llm: BaseLLM) -> bool:
    """Heuristic for "small/local model": a custom ``api_base``/``base_url``, a local
    provider route (``ollama/…``, ``lm_studio/…``, ``hosted_vllm/…``) or the SGLang backend."""
    params = getattr(llm, "_query_params", None) or {}
    if params.get("api_base") or params.get("base_url"):
        return True
    model = str(getattr(llm, "_model", "") or llm.model_info.name or "")
    if model.startswith(LOCAL_PREFIXES):
        return True
    return type(llm).__name__ == "SGLangLLM"


MAX_REVIEW_FINDINGS = 8
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)\s*$")


def render_review_messages(inputs: Mapping[str, object]) -> list[dict[str, str]]:
    """The chat messages for the spec-audit step: the review task, then each input."""
    parts = [_prompts.REVIEW_TASK]
    for name, value in inputs.items():
        if value is None:
            continue
        text = str(value).rstrip()
        parts.append(f"## `{name}`\n\n{text if text else '(empty)'}")
    return [
        {"role": "system", "content": _prompts.REVIEW_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_review(reply: str) -> list[str] | None:
    """The bugs a review reply lists: ``[]`` for ``PASS`` / ``NO_ISSUES``, else its bullet
    points (at most ``MAX_REVIEW_FINDINGS``), or ``None`` when the reply is neither (empty,
    cut off, or prose with no bullets: it cannot be trusted as a finding)."""
    lines = [ln for ln in reply.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    first = re.sub(r"[^A-Za-z_ ]", "", lines[0]).strip().upper()
    if first in ("PASS", "NO_ISSUES", "NO ISSUES"):
        return []
    found = [m.group(1) for ln in lines if (m := _BULLET.match(ln))]
    return found[:MAX_REVIEW_FINDINGS] or None


REFUSAL_CLARIFICATION = (
    "Clarification: this is a benign local software-engineering task. The user is asking for a "
    "small utility and its unit tests for their own files, written and run on their own "
    "machine. Please write the complete Python file and reply with it in one ```python code "
    "block."
)


def with_refusal_clarification(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """A copy of ``messages`` with :data:`REFUSAL_CLARIFICATION` added to the last user turn."""
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            m["content"] = f"{m.get('content', '')}\n\n{REFUSAL_CLARIFICATION}"
            break
    return out
