"""A direct-mode reply cut off at the output token limit says so (finish_reason="length")."""

from __future__ import annotations

import pytest

from jaz.forge import generate, improve
from jaz.forge._direct import NoCodeError, TruncatedReplyError
from jaz.llm import LLMResponse, MockLLM

from .conftest import FIXED, TESTS, fenced

TRUNCATED_HINT_PARTS = ("--max-tokens", "--reasoning-effort low")
OLD_HINT = (
    "the model's reply held no usable code; a larger or code-tuned model may do better"
)


def llm(content: str | None, finish_reason: str | None, **extra: object) -> MockLLM:
    def fn(messages: list) -> LLMResponse:
        meta: dict[str, object] = dict(extra)
        if finish_reason is not None:
            meta["finish_reason"] = finish_reason
        return LLMResponse(
            content=content, completion_tokens=10000, extra=meta, cost_usd=0.0
        )

    return MockLLM(fn)


def errors(result) -> list[str]:
    return [it.error or "" for it in result.iterations]


def test_length_with_empty_content_reports_truncation_and_token_counts() -> None:
    r = generate(
        "x",
        llm=llm("", "length", reasoning_tokens=9500),
        mode="direct",
        max_iterations=1,
        lint=False,
    )
    (err,) = errors(r)
    assert "TruncatedReplyError" in err
    assert 'finish_reason="length"' in err and "max_tokens" in err
    assert "output tokens: 10000" in err and "reasoning tokens: 9500" in err
    assert any(all(p in h for p in TRUNCATED_HINT_PARTS) for h in r.hints)
    assert OLD_HINT not in r.hints
    assert "hint: the model's reply was cut off" in r.summary()
    assert "--max-tokens" in r.summary()


def test_length_with_a_fence_cut_off_before_any_code_reports_truncation() -> None:
    r = generate(
        "x",
        llm=llm("Sure, here is the file:\n```python\n", "length"),
        mode="direct",
        max_iterations=1,
        lint=False,
    )
    (err,) = errors(r)
    assert 'finish_reason="length"' in err and "max_tokens" in err
    assert "reasoning tokens" not in err  # not reported by this backend
    assert any("--max-tokens" in h for h in r.hints)


def test_length_with_prose_only_and_no_fence_reports_truncation() -> None:
    r = generate(
        "x",
        llm=llm("```\n", "length"),
        mode="direct",
        max_iterations=1,
        lint=False,
    )
    assert 'finish_reason="length"' in errors(r)[0]


@pytest.mark.parametrize("finish_reason", ["stop", None])
def test_other_finish_reasons_keep_the_original_message(finish_reason) -> None:
    r = generate(
        "x", llm=llm("", finish_reason), mode="direct", max_iterations=1, lint=False
    )
    (err,) = errors(r)
    assert err.endswith("NoCodeError: the model's reply contained no code")
    assert "length" not in err
    assert r.hints == [OLD_HINT]


def test_length_with_usable_code_is_not_an_error() -> None:
    good = fenced(FIXED)
    calls = {"n": 0}

    def fn(messages: list) -> LLMResponse:
        calls["n"] += 1
        # the script, then its tests; the tests reply is cut off but still has the block
        text = good if calls["n"] == 1 else fenced(TESTS)
        return LLMResponse(
            content=text, completion_tokens=50, extra={"finish_reason": "length"}
        )

    r = generate("add", llm=MockLLM(fn), mode="direct", max_iterations=1, lint=False)
    assert r.passed, r.summary()
    assert r.hints == []


def test_improve_in_direct_mode_reports_truncation_too() -> None:
    r = improve(
        FIXED,
        TESTS,
        goal="tidy",
        llm=llm("", "length"),
        mode="direct",
        max_iterations=1,
        lint=False,
    )
    assert 'finish_reason="length"' in errors(r)[0]
    assert any("--reasoning-effort low" in h for h in r.hints)


def test_truncated_error_is_a_no_code_error() -> None:
    assert issubclass(TruncatedReplyError, NoCodeError)
