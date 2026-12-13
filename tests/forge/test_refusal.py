"""Local-model false refusals: detected, retried once, and never written out as code."""

from __future__ import annotations

import pytest

from jaz.forge import generate, improve
from jaz.forge._direct import NoCodeError, RefusalError, extract_code, is_refusal
from jaz.llm import MockLLM

from .conftest import FIXED, TESTS, fenced, task_of

CURLY = "I’m sorry, but I can’t complete that request."
REFUSAL_HINT = "the model refused the request"


# --- detection --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        CURLY,
        "I'm sorry, but I can't complete that request.",
        "I cannot complete this request.",
        "I can't help with that.",
        "Sorry, I can’t do that.",
        "I won't write code that deletes files.",
        "As an AI language model, I cannot assist with this.",
        "Unfortunately, I am unable to help with deleting user files.",
    ],
)
def test_refusals_raise_refusal_error(reply: str) -> None:
    assert is_refusal(reply)
    with pytest.raises(RefusalError, match="refused the request"):
        extract_code(reply)


def test_refusal_error_is_a_no_code_error() -> None:
    assert issubclass(RefusalError, NoCodeError)


@pytest.mark.parametrize(
    "reply",
    ["Here is a summary of the plan.", "Let me think about how to do this first."],
)
def test_short_unfenced_prose_with_no_python_is_no_code(reply: str) -> None:
    with pytest.raises(NoCodeError, match="only prose"):
        extract_code(reply)


@pytest.mark.parametrize(
    "code",
    [
        "def f():\n    return 1\n",
        "def f(:\n    pass\n",  # broken Python: kept for the syntax check
        "import os\nx = \n",
        "x = 1\nif x\n",
        "print('sorry')\n",  # a call, not a refusal
        "# no new tests\n",
        'MSG = "I can\'t"\nprint(MSG)\n',
    ],
)
def test_unfenced_python_is_still_returned(code: str) -> None:
    out = extract_code(code)  # no RefusalError / NoCodeError
    assert out.strip()  # returned, not rejected (trailing blanks may be trimmed)


def test_fenced_code_is_unaffected_by_refusal_text_around_it() -> None:
    reply = f"{CURLY} Just kidding:\n```python\ndef f():\n    return 1\n```\n"
    assert extract_code(reply) == "def f():\n    return 1\n"


# --- the retry --------------------------------------------------------------------------------


class Scripted:
    """Replies per call, recording each prompt."""

    def __init__(self, *replies: str | list[str]) -> None:
        self.queues: dict[str, list[str]] = {
            k: ([v] if isinstance(v, str) else list(v))
            for k, v in zip(("write_script", "write_tests"), replies, strict=False)
        }
        self.prompts: list[tuple[str, str]] = []

    def __call__(self, messages: list) -> str:
        kind = task_of(messages)
        text = "\n".join(str(m.get("content", "")) for m in messages)
        self.prompts.append((kind, text))
        queue = self.queues[kind]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def count(self, kind: str) -> int:
        return sum(k == kind for k, _ in self.prompts)

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)


def test_one_retry_with_a_clarification_succeeds(tmp_path) -> None:
    model = Scripted([CURLY, fenced(FIXED)], fenced(TESTS))
    result = generate("tidy files", llm=model.llm, mode="direct", lint=False)
    assert result.passed, result.summary()
    assert len(result.iterations) == 1 and result.candidate is not None
    assert result.candidate.script == FIXED  # nothing of the refusal reached the script
    assert model.count("write_script") == 2
    first, second = [p for k, p in model.prompts if k == "write_script"]
    assert "Clarification" not in first
    assert "benign local software-engineering task" in second
    assert "```python code block" in second
    assert not any(REFUSAL_HINT in h for h in result.hints)


def test_the_retry_reply_is_kept_in_the_iteration_replies() -> None:
    model = Scripted([CURLY, fenced(FIXED)], fenced(TESTS))
    result = generate("tidy files", llm=model.llm, mode="direct", lint=False)
    assert CURLY in result.iterations[0].replies
    assert fenced(FIXED) in result.iterations[0].replies


def test_two_refusals_surface_the_error_with_a_helpful_hint() -> None:
    model = Scripted(CURLY, fenced(TESTS))
    result = generate(
        "tidy files", llm=model.llm, mode="direct", lint=False, max_iterations=1
    )
    assert not result.passed
    error = result.iterations[0].error or ""
    assert "RefusalError" in error and "after one retry" in error
    assert model.count("write_script") == 2  # exactly one retry, not more
    assert any(REFUSAL_HINT in h for h in result.hints)
    assert any("--reasoning-effort low" in h for h in result.hints)
    assert result.candidate is None  # no refusal prose became a candidate


def test_a_refusal_of_the_tests_step_is_retried_too() -> None:
    model = Scripted(fenced(FIXED), [CURLY, fenced(TESTS)])
    result = generate("tidy files", llm=model.llm, mode="direct", lint=False)
    assert result.passed and model.count("write_tests") == 2


def test_no_retry_when_the_call_budget_is_used_up() -> None:
    model = Scripted(CURLY, fenced(TESTS))
    result = generate(
        "tidy files", llm=model.llm, mode="direct", lint=False, calls_budget=1
    )
    assert model.count("write_script") == 1
    assert "RefusalError" in (result.iterations[0].error or "")
    assert any(REFUSAL_HINT in h for h in result.hints)


def test_improve_retries_a_refusal_as_well() -> None:
    calls: list[str] = []

    def fn(messages: list) -> str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        calls.append(text)
        if "Improve it according to `goal`" in text:
            return CURLY if "Clarification" not in text else fenced(FIXED)
        return fenced("# no new tests\n")

    result = improve(
        FIXED, TESTS, goal="tidy", llm=MockLLM(fn), mode="direct", lint=False
    )
    assert result.passed, result.summary()
    assert sum("Clarification" in c for c in calls) == 1
