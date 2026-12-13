"""Spec-aware test-writer prompts, and the opt-in ``--review`` spec audit."""

from __future__ import annotations

import pytest

from jaz.forge import (
    ForgeResult,
    PipelineResult,
    _cli,
    generate,
    improve,
    pipeline,
)
from jaz.forge import _pipeline as pl
from jaz.forge._cli import build_parser, main
from jaz.forge._direct import parse_review
from jaz.forge._prompts import TASKS
from jaz.llm import LLMResponse, MockLLM

from .conftest import FIXED, TESTS, FakeModel, fenced

BUG = (
    "- add(): the spec says add() returns the sum, but it also deletes the keeper file"
)
SCRIPT_V2 = FIXED.replace("Return a plus b.", "Return the sum of a and b.")
TESTS_V2 = TESTS.replace("test_add", "test_add_spec")
COMMON = {"mode": "direct", "lint": False, "max_iterations": 4}


def model(**replies) -> FakeModel:
    base = {
        "write_script": fenced(FIXED),
        "write_tests": fenced(TESTS),
        "repair_script": fenced(SCRIPT_V2),
        "repair_tests": fenced(TESTS_V2),
        "review": "PASS",
    }
    return FakeModel(**{**base, **replies})


def reviews(m: FakeModel) -> int:
    return m.kinds().count("review")


# --- 1. test-writer prompt rules ------------------------------------------------------------


@pytest.mark.parametrize("kind", ["write_tests", "repair_tests", "improve_tests"])
def test_spec_test_rules_are_in_the_test_writing_prompts(kind: str) -> None:
    text = TASKS[kind]
    source = "goal" if kind == "improve_tests" else "spec"
    assert f"Derive every expected value from `{source}`" in text
    assert "must FAIL on the bug" in text
    assert "dry-run/skip/cancel leaves every file untouched" in text
    assert "NOT removed, altered, or listed in generated" in text
    assert (
        "real directories under `tmp_path` that are not the working directory" in text
    )
    assert "do not\n  `monkeypatch` away path resolution or error handling" in text


@pytest.mark.parametrize(
    "kind", ["characterize", "fix_characterization", "write_script"]
)
def test_characterization_and_script_prompts_do_not_get_the_spec_rules(
    kind: str,
) -> None:
    # Characterization tests pin down what the script does; the script writer is not a tester.
    assert "Derive every expected value" not in TASKS[kind]


def test_repair_prompts_explain_review_findings() -> None:
    for kind in ("repair_script", "repair_tests", "improve_script", "improve_tests"):
        assert "`review`" in TASKS[kind]


def test_the_spec_rules_reach_the_model() -> None:
    m = model()
    generate("add numbers", llm=m.llm, **COMMON)
    assert "Derive every expected value from `spec`" in m.prompts("write_tests")[0]


# --- reply parsing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply", ["PASS", "pass", "  PASS.\n", "NO_ISSUES", "**PASS**"]
)
def test_parse_review_pass(reply: str) -> None:
    assert parse_review(reply) == []


def test_parse_review_bullets() -> None:
    reply = "- a bug\n* another\n1. third\nsome prose\n"
    assert parse_review(reply) == ["a bug", "another", "third"]
    assert len(parse_review("\n".join(f"- bug {i}" for i in range(30)))) == 8  # type: ignore[arg-type]


@pytest.mark.parametrize("reply", ["", "   \n", "It looks fine to me, nothing wrong."])
def test_parse_review_unusable(reply: str) -> None:
    assert parse_review(reply) is None


# --- 2. the review pass -----------------------------------------------------------------------


def test_default_makes_no_review_calls() -> None:
    m = model(review=BUG)
    r = generate("add", llm=m.llm, **COMMON)
    assert r.passed and reviews(m) == 0
    assert m.kinds() == ["write_script", "write_tests"]


def test_review_pass_costs_one_call_and_finishes_passed() -> None:
    m = model(review="PASS")
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert r.passed and len(r.iterations) == 1
    assert m.kinds() == ["write_script", "write_tests", "review"]
    prompt = m.prompts("review")[0]
    assert "## `spec`\n\nadd" in prompt
    assert "## `script`" in prompt and "## `tests`" in prompt
    assert "return a + b" in prompt
    assert r.hints == []


def test_review_findings_repair_tests_and_script_then_pass_without_looping() -> None:
    m = model(review=BUG)  # would keep reporting the bug if asked again
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert r.passed, r.summary()
    assert [it.index for it in r.iterations] == [1, 2]
    first = r.iterations[0].report
    assert first is not None and [c.name for c in first.failed] == ["review"]
    assert "the keeper file" in str(first)
    assert m.kinds() == [
        "write_script",
        "write_tests",
        "review",
        "repair_tests",  # the tests may have codified the bug
        "repair_script",
    ]
    assert reviews(m) == 1
    assert "the keeper file" in m.prompts("repair_tests")[0]
    assert "the keeper file" in m.prompts("repair_script")[0]
    assert r.candidate is not None and r.candidate.script == SCRIPT_V2
    assert r.candidate.tests == TESTS_V2


def test_review_runs_only_after_the_automated_checks_pass() -> None:
    wrong = TESTS.replace("== 5", "== 6")
    m = model(write_tests=fenced(wrong), repair_tests=fenced(TESTS), review="PASS")
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert r.passed and len(r.iterations) == 2
    assert m.kinds().index("review") > m.kinds().index("repair_tests")
    assert reviews(m) == 1
    assert [c.name for c in r.iterations[0].report.failed] == ["pytest"]  # type: ignore[union-attr]


def test_review_on_the_last_round_is_advisory_and_the_run_passes() -> None:
    m = model(review=BUG)
    r = generate(
        "add", llm=m.llm, review=True, mode="direct", lint=False, max_iterations=1
    )
    assert r.passed
    check = next(c for c in r.iterations[0].report.checks if c.name == "review")  # type: ignore[union-attr]
    assert check.passed and check.advisory and "the keeper file" in check.output
    assert m.kinds() == ["write_script", "write_tests", "review"]


def test_review_that_cannot_be_asked_or_understood_never_fails_the_run() -> None:
    unreadable = model(review="Looks fine to me.")
    r = generate("add", llm=unreadable.llm, review=True, **COMMON)
    assert r.passed and any("ignored" in h for h in r.hints)

    # A budget that covers the two writes but not the review: the review is skipped.
    m = model(review=BUG)
    r = generate("add", llm=m.llm, review=True, calls_budget=2, **COMMON)
    assert r.passed and reviews(m) == 0
    assert any("review was skipped" in h for h in r.hints)


def test_review_progress_label_and_timing() -> None:
    labels: list[str] = []
    m = model(review="PASS")
    r = generate(
        "add",
        llm=m.llm,
        review=True,
        on_phase=lambda e: labels.append(e.label),
        **COMMON,
    )
    assert "reviewing against spec" in labels
    assert "review" in [name for name, _ in r.iterations[0].phase_times]


def test_improve_reviews_the_new_script_against_the_goal() -> None:
    m = FakeModel(
        improve_script=fenced(SCRIPT_V2),
        improve_tests=fenced("# no new tests\n"),
        review=[BUG, "PASS"],
        repair_script=fenced(SCRIPT_V2),
    )
    r = improve(
        FIXED,
        TESTS,
        goal="document add",
        llm=m.llm,
        mode="direct",
        lint=False,
        max_iterations=4,
        review=True,
    )
    assert r.passed, r.summary()
    assert reviews(m) == 1
    prompt = m.prompts("review")[0]
    assert "## `spec`\n\ndocument add" in prompt
    assert "## `locked_tests`" in prompt
    # The repair round rewrote the new tests too, then the script.
    assert m.kinds()[-2:] == ["improve_tests", "improve_script"]


def test_improve_without_tests_does_not_review_the_characterization_baseline() -> None:
    m = FakeModel(
        characterize=fenced(TESTS),
        improve_script=fenced(SCRIPT_V2),
        improve_tests=fenced("# no new tests\n"),
        review="PASS",
    )
    r = improve(
        FIXED, None, goal="docs", llm=m.llm, mode="direct", lint=False, review=True
    )
    assert r.passed
    assert m.kinds().count("review") == 1
    assert m.kinds().index("review") > m.kinds().index("improve_script")


def test_a_review_failure_in_agent_mode_uses_a_plain_completion() -> None:
    seen: list[str] = []

    def fn(messages: list) -> LLMResponse | str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "Audit `script` against `spec`" in text:
            seen.append("review")
            return "PASS"
        if "Write a pytest test module" in text:
            return f"return {TESTS!r}"
        return f"return {FIXED!r}"

    r = generate(
        "add", llm=MockLLM(fn), mode="agent", lint=False, review=True, max_iterations=2
    )
    assert r.passed, r.summary()
    assert seen == ["review"]


# --- the command line ---------------------------------------------------------------------------

COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


@pytest.mark.parametrize("command", list(COMMANDS))
def test_review_flag_defaults_to_false(command: str) -> None:
    p = build_parser()
    assert p.parse_args(COMMANDS[command]).review is False
    assert p.parse_args([*COMMANDS[command], "--review"]).review is True


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch, tmp_path):
    got: dict[str, object] = {}

    def idle(*a, **k):
        got.update(k)
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "_build_llm", lambda *a, **k: object())
    monkeypatch.setattr(_cli, "generate", idle)
    monkeypatch.setattr(_cli, "improve", idle)
    monkeypatch.setattr(
        _cli,
        "pipeline",
        lambda *a, **k: (
            got.update(k)
            or PipelineResult(stages=[], stage_names=[], script_name="p.py")
        ),
    )
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "none")
    (tmp_path / "s.py").write_text("x = 1\n")
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "00-a.md").write_text("a")
    return got


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_passes_review_to_the_library(command: str, seen, tmp_path) -> None:
    argv = {
        "generate": ["generate", "spec", "-o", str(tmp_path / "o.py")],
        "improve": ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")],
        "pipeline": ["pipeline", str(tmp_path / "specs"), "-o", str(tmp_path / "p.py")],
    }[command]
    main([*argv, "--no-progress"])
    assert seen["review"] is False
    main([*argv, "--no-progress", "--review"])
    assert seen["review"] is True


def test_pipeline_passes_review_to_every_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "00-a.md").write_text("a")
    (specs / "01-b.md").write_text("b")
    got: list[object] = []

    def fake(script_or_spec, *a, **kw):
        got.append(kw["review"])
        return ForgeResult(
            status="passed",
            iterations=[],
            candidate=__import__("jaz.forge", fromlist=["Candidate"]).Candidate(
                script=FIXED, tests=TESTS
            ),
            script_name="script.py",
        )

    monkeypatch.setattr(pl, "generate", fake)
    monkeypatch.setattr(pl, "improve", fake)
    pipeline(specs, tmp_path / "script.py", llm=object(), review=True)
    assert got == [True, True]
