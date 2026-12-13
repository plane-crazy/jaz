"""``--repl-iterations`` (alias of ``--max-turns``): REPL turns per agent step."""

from __future__ import annotations

import pytest

from jaz.forge import ForgeResult, PipelineResult, _cli, generate
from jaz.forge._cli import build_parser, main
from jaz.forge._forge import DEFAULT_MAX_AGENT_TURNS
from jaz.llm import MockLLM

COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


@pytest.mark.parametrize("command", list(COMMANDS))
def test_default_is_unchanged_and_both_names_work(command: str) -> None:
    p = build_parser()
    assert p.parse_args(COMMANDS[command]).max_turns == 10 == DEFAULT_MAX_AGENT_TURNS
    assert p.parse_args([*COMMANDS[command], "--repl-iterations", "12"]).max_turns == 12
    assert p.parse_args([*COMMANDS[command], "--max-turns", "9"]).max_turns == 9
    assert p.parse_args([*COMMANDS[command], "--repl-iterations", "0"]).max_turns == 0


@pytest.mark.parametrize("bad", ["-1", "abc", "2.5"])
def test_invalid_values_exit_2(bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["generate", "x", "--repl-iterations", bad])
    assert exc.value.code == 2
    assert "--max-turns" in capsys.readouterr().err


def test_help_says_agent_only_and_budget(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--repl-iterations" in out
    assert "no effect in --mode direct" in out
    assert "counts against --max- calls" in out or "counts against --max-calls" in out


@pytest.mark.parametrize("bad", [0, -3])
def test_api_rejects_a_cap_below_one(bad: int) -> None:
    with pytest.raises(ValueError, match="max_agent_turns must be >= 1"):
        generate("x", llm=MockLLM(lambda m: "return 'x'"), max_agent_turns=bad)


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
def test_cli_passes_the_limit_to_the_library(command: str, seen, tmp_path) -> None:
    argv = {
        "generate": ["generate", "spec", "-o", str(tmp_path / "o.py")],
        "improve": ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")],
        "pipeline": ["pipeline", str(tmp_path / "specs"), "-o", str(tmp_path / "p.py")],
    }[command]
    main([*argv, "--no-progress"])
    assert seen["max_agent_turns"] == 10
    main([*argv, "--no-progress", "--repl-iterations", "12"])
    assert seen["max_agent_turns"] == 12
    main([*argv, "--no-progress", "--repl-iterations", "0"])
    assert seen["max_agent_turns"] is None


def test_agent_gets_more_turns_and_each_turn_counts_against_max_calls() -> None:
    calls = {"n": 0}

    def looping(messages: list) -> str:
        calls["n"] += 1
        return "x = 1"  # never returns a file: uses up every REPL turn

    result = generate(
        "add",
        llm=MockLLM(looping),
        mode="agent",
        max_agent_turns=10,
        max_iterations=1,
        calls_budget=30,
    )
    assert not result.passed
    assert "after 10 REPL iterations" in (result.iterations[0].error or "")
    assert calls["n"] == 10  # one LLM call per REPL turn

    calls["n"] = 0
    result = generate(
        "add",
        llm=MockLLM(looping),
        mode="agent",
        max_agent_turns=10,
        max_iterations=3,
        calls_budget=4,  # the budget, not the turn cap, ends the step
    )
    assert calls["n"] <= 4
    assert result.status == "budget_exhausted"


def test_the_agent_hint_mentions_the_flag() -> None:
    result = generate(
        "add",
        llm=MockLLM(lambda m: "x = 1"),
        mode="agent",
        max_agent_turns=2,
        max_iterations=1,
    )
    assert any("--repl-iterations" in h and "--max-turns" in h for h in result.hints)


def test_direct_mode_ignores_the_limit() -> None:
    from .conftest import FIXED, TESTS, FakeModel, fenced

    model = FakeModel(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    result = generate(
        "add", llm=model.llm, mode="direct", max_agent_turns=1, lint=False
    )
    assert result.passed
    assert model.kinds() == ["write_script", "write_tests"]
