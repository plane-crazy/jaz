"""Transient HTTP 400 (``BadRequestError``) responses: tolerated a couple of times in a row,
permanent ones fail fast."""

from __future__ import annotations

import pytest

from jaz.exceptions import (
    AuthenticationError,
    BadRequestError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
)
from jaz.forge import generate, improve
from jaz.llm import MockLLM

from .conftest import FIXED, TESTS, fenced, ret, task_of

BARE_400 = "OpenAIException - Error code: 400"


class AgentServer:
    """Agent-mode twin of ``Server``: replies are REPL code."""

    def __init__(self, plan: list[str]) -> None:
        self.plan = list(plan)
        self.calls = 0

    def __call__(self, messages: list) -> str:
        self.calls += 1
        kind = task_of(messages)
        if self.plan and self.plan.pop(0) == "400":
            raise BadRequestError(BARE_400)
        return ret(TESTS if kind in ("write_tests", "repair_tests") else FIXED)

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)


class Server:
    """Answers forge tasks with fenced files; ``script`` says what happens on each call
    (``"400"`` raises the bare LM Studio rejection, anything else is served normally)."""

    def __init__(self, plan: list[str] | None = None, error: Exception | None = None):
        self.plan = list(plan or [])
        self.error = error or BadRequestError(BARE_400)
        self.calls = 0
        self.kinds: list[str] = []

    def __call__(self, messages: list) -> str:
        self.calls += 1
        kind = task_of(messages)
        self.kinds.append(kind)
        action = self.plan.pop(0) if self.plan else "ok"
        if action == "400":
            raise self.error
        if kind in ("write_tests", "repair_tests", "improve_tests"):
            return fenced(TESTS)
        return fenced(FIXED)

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)


DIRECT = {"mode": "direct", "lint": False, "max_iterations": 10}


def errors(result) -> list[str]:
    return [it.error or "" for it in result.iterations]


# --- transient ---------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_a_transient_400_during_generation_is_one_lost_iteration(mode: str) -> None:
    server = Server(["400"])
    if mode == "agent":
        agent = AgentServer(["400"])
        result = generate("add", llm=agent.llm, **{**DIRECT, "mode": mode})
    else:
        result = generate("add", llm=server.llm, **{**DIRECT, "mode": mode})
    assert result.passed, result.summary()
    assert result.status == "passed"
    assert errors(result)[0].startswith("jaz.exceptions.BadRequestError")
    assert "continuing with the next iteration" in errors(result)[0]
    assert "1 of 2" in errors(result)[0]


def test_transient_400s_during_repair_recover() -> None:
    # iteration 1 writes a buggy script; then repair hits two 400s in a row, then succeeds.
    buggy = FIXED.replace("a + b", "a - b")
    server = Server(["ok", "ok", "400", "400", "ok", "ok"])
    original = server.__call__

    def call(messages):
        out = original(messages)
        if server.calls == 1:
            return fenced(buggy)
        return out

    result = generate("add", llm=MockLLM(call), **DIRECT)
    assert result.passed, result.summary()
    lost = [e for e in errors(result) if "BadRequestError" in e]
    assert len(lost) == 2
    assert "2 of 2" in lost[1]


def test_the_counter_resets_after_a_step_that_got_an_answer() -> None:
    # 400, ok, 400, ok, 400 ... never two in a row after a good step: the run survives.
    # Calls: iteration 1 fails on its first call; iterations 2 and 3 each write script and
    # tests, with one 400 on the script call. Never two failed iterations in a row? It is:
    # 400 | ok ok | 400 -> so alternate at iteration level.
    server = Server(["400", "ok", "ok", "400", "ok", "ok"])
    result = generate("add", llm=server.llm, **DIRECT)
    assert result.passed, result.summary()


def test_improve_survives_a_transient_400() -> None:
    server = Server(["400"])
    result = improve(FIXED, TESTS, goal="tidy", llm=server.llm, **DIRECT)
    assert result.passed, result.summary()


# --- persistent --------------------------------------------------------------------------------


def test_persistent_400s_abort_after_the_cap_without_looping() -> None:
    server = Server(["400"] * 1000)
    result = generate("add", llm=server.llm, **{**DIRECT, "max_iterations": 1000})
    assert result.status == "llm_error"
    assert server.calls == 3  # two tolerated, the third gives up
    assert len(result.iterations) == 3
    assert "3 rejected requests (HTTP 400) in a row; giving up" in errors(result)[-1]
    assert "Error code: 400" in result.error  # type: ignore[operator]


def test_persistent_400s_in_improve_abort_after_the_cap() -> None:
    server = Server(["400"] * 50)
    result = improve(FIXED, TESTS, goal="tidy", llm=server.llm, **DIRECT)
    assert result.status == "llm_error" and server.calls == 3


# --- permanent ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError("This model's maximum context length is 8192 tokens"),
        BadRequestError("The request exceeds the available context size (n_ctx)"),
        BadRequestError("Invalid model: nope"),
        BadRequestError("model 'x' not found"),
        ContextWindowExceededError("too long"),
        ContentPolicyViolationError("blocked"),
    ],
)
def test_permanent_400s_fail_fast(error: Exception) -> None:
    server = Server(["400"] * 10, error=error)
    result = generate("add", llm=server.llm, **DIRECT)
    assert result.status == "llm_error"
    assert server.calls == 1
    assert "continuing" not in errors(result)[0]


def test_other_llm_errors_still_stop_immediately() -> None:
    def boom(messages):
        raise AuthenticationError("bad key")

    result = generate("add", llm=MockLLM(boom), **DIRECT)
    assert result.status == "llm_error" and len(result.iterations) == 1


# --- call budget ----------------------------------------------------------------------------------


def test_the_call_budget_is_respected() -> None:
    server = Server(["400", "400", "ok", "ok", "ok", "ok", "ok"])
    result = generate("add", llm=server.llm, calls_budget=3, **DIRECT)
    assert server.calls <= 3
    assert result.status in ("budget_exhausted", "max_iterations", "passed")


# --- the review pass ---------------------------------------------------------------------------------


class Reviewer(Server):
    def __init__(self, review_plan: list[str]) -> None:
        super().__init__()
        self.review_plan = list(review_plan)
        self.review_calls = 0

    def __call__(self, messages: list) -> str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "Audit `script` against `spec`" in text:
            self.calls += 1
            self.review_calls += 1
            action = self.review_plan.pop(0) if self.review_plan else "PASS"
            if action == "400":
                raise BadRequestError(BARE_400)
            return action
        return super().__call__(messages)


def test_review_retries_once_after_a_transient_400() -> None:
    r = Reviewer(["400", "PASS"])
    result = generate("add", llm=r.llm, review=True, **DIRECT)
    assert result.passed and r.review_calls == 2
    assert not any("review was skipped" in h for h in result.hints)


def test_review_gives_up_cleanly_after_two_400s() -> None:
    r = Reviewer(["400", "400"])
    result = generate("add", llm=r.llm, review=True, **DIRECT)
    assert result.passed and result.status == "passed"
    assert r.review_calls == 2
    assert any("review was skipped" in h for h in result.hints)


def test_review_does_not_retry_a_permanent_400() -> None:
    r = Reviewer([])

    def failing(messages: list) -> str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "Audit `script` against `spec`" in text:
            r.review_calls += 1
            raise BadRequestError("maximum context length exceeded")
        return Server.__call__(r, messages)

    result = generate("add", llm=MockLLM(failing), review=True, **DIRECT)
    assert result.passed and r.review_calls == 1
    assert any("review was skipped" in h for h in result.hints)
