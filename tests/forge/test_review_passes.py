"""``--review [N]``: several spec-review passes, and the REPL-turn default of 10."""

from __future__ import annotations

import pytest

from jaz.forge import ForgeResult, PipelineResult, _cli, generate, improve
from jaz.forge._cli import build_parser, main
from jaz.forge._forge import DEFAULT_MAX_AGENT_TURNS
from jaz.llm import MockLLM

from .conftest import FIXED, TESTS, fenced, task_of

BUG = "- add(): returns the sum but the spec requires something else"
SCRIPT_V2 = FIXED.replace("Return a plus b.", "Return the sum of a and b.")
SCRIPT_V3 = FIXED.replace("Return a plus b.", "Return a added to b.")
COMMON = {"mode": "direct", "lint": False, "max_iterations": 8}


class ReviewModel:
    """Script/test writer that improves the script on each repair; reviews answer from a plan."""

    def __init__(self, reviews: list[str]) -> None:
        self.reviews = list(reviews)
        self.kinds: list[str] = []
        self.reviewed_scripts: list[str] = []
        self.repairs = 0

    def __call__(self, messages: list) -> str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "Audit `script` against `spec`" in text:
            self.kinds.append("review")
            self.reviewed_scripts.append(text)
            return self.reviews.pop(0) if len(self.reviews) > 1 else self.reviews[0]
        kind = task_of(messages)
        self.kinds.append(kind)
        if kind in ("write_tests", "repair_tests"):
            return fenced(TESTS)
        if kind in ("repair_script",):
            self.repairs += 1
            return fenced(SCRIPT_V2 if self.repairs == 1 else SCRIPT_V3)
        return fenced(FIXED)

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)

    def count(self, kind: str) -> int:
        return self.kinds.count(kind)


def test_default_turns_is_10() -> None:
    assert DEFAULT_MAX_AGENT_TURNS == 10


def test_a_failed_review_is_followed_by_another_on_the_repaired_version() -> None:
    m = ReviewModel([BUG, "PASS"])
    r = generate("add", llm=m.llm, review=2, **COMMON)
    assert r.passed, r.summary()
    assert m.count("review") == 2
    # The second review saw the repaired script, not the first one.
    assert "Return the sum of a and b." in m.reviewed_scripts[1]
    assert "Return the sum of a and b." not in m.reviewed_scripts[0]
    assert r.hints == []


def test_default_of_one_pass_keeps_the_old_behaviour_and_hints_when_unreviewed() -> (
    None
):
    m = ReviewModel([BUG])
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert r.passed
    assert m.count("review") == 1
    assert any("review pass(es) were used up" in h for h in r.hints)
    assert "--review count" in r.summary()


def test_passes_used_up_with_the_last_review_failing_passes_with_a_hint() -> None:
    m = ReviewModel([BUG])  # every review reports the bug
    r = generate("add", llm=m.llm, review=3, **COMMON)
    assert r.passed and r.status == "passed"
    assert m.count("review") == 3
    assert any("3 review pass(es) were used up" in h for h in r.hints)
    assert "Return a added to b." in (r.candidate.script if r.candidate else "")


def test_a_later_pass_that_passes_leaves_no_hint() -> None:
    m = ReviewModel([BUG, BUG, "PASS"])
    r = generate("add", llm=m.llm, review=3, **COMMON)
    assert r.passed and m.count("review") == 3
    assert r.hints == []


def test_review_false_or_absent_makes_no_review_calls() -> None:
    for kw in ({}, {"review": False}):
        m = ReviewModel([BUG])
        r = generate("add", llm=m.llm, **kw, **COMMON)
        assert r.passed and m.count("review") == 0


def test_review_true_is_one_pass() -> None:
    m = ReviewModel([BUG])
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert r.passed and m.count("review") == 1


def test_review_calls_count_against_the_call_budget() -> None:
    m = ReviewModel([BUG])
    # 2 writes + review + repair tests + repair script = 5 calls; budget 4 stops before repair ends
    r = generate("add", llm=m.llm, review=3, calls_budget=3, **COMMON)
    assert len(m.kinds) <= 3
    assert r.status == "budget_exhausted"


def test_improve_supports_review_passes() -> None:
    class M(ReviewModel):
        def __call__(self, messages: list) -> str:
            text = "\n".join(str(m.get("content", "")) for m in messages)
            if "Audit `script` against `spec`" in text:
                return super().__call__(messages)
            kind = task_of(messages)
            self.kinds.append(kind)
            if kind == "improve_tests":
                return fenced("# no new tests\n")
            if kind == "improve_script":
                self.repairs += 1
                return fenced(SCRIPT_V2 if self.repairs == 1 else SCRIPT_V3)
            raise AssertionError(kind)

    m = M([BUG, "PASS"])
    r = improve(
        FIXED,
        TESTS,
        goal="docs",
        llm=m.llm,
        review=2,
        mode="direct",
        lint=False,
        max_iterations=8,
    )
    assert r.passed, r.summary()
    assert m.count("review") == 2


def test_a_review_that_fails_on_the_last_iteration_is_advisory_without_the_exhausted_hint() -> (
    None
):
    m = ReviewModel([BUG])
    r = generate(
        "add",
        llm=m.llm,
        review=3,
        mode="direct",
        lint=False,
        max_iterations=1,
    )
    assert r.passed
    assert not any("used up" in h for h in r.hints)


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2"])
def test_api_rejects_bad_review_values(bad) -> None:
    with pytest.raises(ValueError, match="review must be"):
        generate("x", llm=MockLLM(lambda m: "x"), review=bad)


# --- CLI ----------------------------------------------------------------------------------------

COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


@pytest.mark.parametrize("command", list(COMMANDS))
def parsed(argv: list[str]):
    from jaz.forge._cli import _split_review_count

    return build_parser().parse_args(_split_review_count(argv))


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_default_and_parsing(command: str) -> None:
    base = COMMANDS[command]
    assert parsed(base).review is None  # no review
    assert parsed([*base, "--review"]).review == 1
    assert parsed([*base, "--review", "3"]).review == 3
    assert parsed([*base, "--review=3"]).review == 3
    assert (
        parsed([base[0], "--review", *base[1:]]).review == 1
    )  # bare --review before the positional
    assert parsed([base[0], "--review=3", *base[1:]]).review == 3


def test_bare_review_before_a_positional_leaves_it_alone() -> None:
    a = parsed(["generate", "--review", "count the words"])
    assert a.review == 1 and a.spec == "count the words"
    a = parsed(["pipeline", "--review", "specs/dupfinder", "-o", "o.py"])
    assert a.review == 1 and a.spec_dir == "specs/dupfinder"
    a = parsed(["improve", "--review", "s.py"])
    assert a.review == 1 and a.script == "s.py"
    a = parsed(["pipeline", "--review", "2", "specs/dupfinder", "-o", "o.py"])
    assert a.review == 2 and a.spec_dir == "specs/dupfinder"


@pytest.mark.parametrize("bad", ["0", "-2", "1.5"])
def test_cli_rejects_bad_counts(bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        parsed(["generate", "x", f"--review={bad}"])
    assert exc.value.code == 2
    assert "--review" in capsys.readouterr().err


def test_cli_help_describes_the_optional_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--review [N]" in out and "Bare --review is 1 pass" in out
    assert "--review-passes" not in out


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
def test_cli_passes_review_through(command: str, seen, tmp_path) -> None:
    argv = {
        "generate": ["generate", "spec", "-o", str(tmp_path / "o.py")],
        "improve": ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")],
        "pipeline": ["pipeline", str(tmp_path / "specs"), "-o", str(tmp_path / "p.py")],
    }[command]
    main([*argv, "--no-progress"])
    assert seen["review"] is False and "review_passes" not in seen
    main([*argv, "--no-progress", "--review"])
    assert seen["review"] == 1
    main([*argv, "--no-progress", "--review", "4"])
    assert seen["review"] == 4
