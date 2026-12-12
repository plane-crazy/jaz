"""``--reasoning-effort`` (default medium; ``off`` sends nothing)."""

from __future__ import annotations

import pytest

from jaz.forge import ForgeResult, PipelineResult, _cli
from jaz.forge._cli import DEFAULT_REASONING_EFFORT, _build_llm, build_parser, main

LOCAL = "openai/llama-3.1-8b-instruct"
COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


@pytest.mark.parametrize("command", list(COMMANDS))
def test_default_is_medium_for_every_command(command: str) -> None:
    args = build_parser().parse_args(COMMANDS[command])
    assert args.reasoning_effort == "medium" == DEFAULT_REASONING_EFFORT


@pytest.mark.parametrize("value", ["low", "medium", "high", "off"])
def test_accepted_values(value: str) -> None:
    args = build_parser().parse_args(["generate", "x", "--reasoning-effort", value])
    assert args.reasoning_effort == value


@pytest.mark.parametrize("bad", ["none", "extreme", "MEDIUM", ""])
def test_invalid_values_exit_2(bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["generate", "x", "--reasoning-effort", bad])
    assert exc.value.code == 2
    assert "--reasoning-effort" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["low", "medium", "high"])
def test_effort_reaches_litellm_for_a_local_openai_compatible_model(value: str) -> None:
    llm = _build_llm(LOCAL, "http://localhost:1234/v1", None, None, None, value)
    assert llm._query_params["reasoning_effort"] == value


def test_off_and_not_given_send_no_reasoning_effort() -> None:
    assert (
        "reasoning_effort"
        not in _build_llm(LOCAL, None, None, None, None, "off")._query_params
    )
    assert "reasoning_effort" not in _build_llm(LOCAL, None)._query_params


def test_a_model_that_does_not_reason_gets_no_reasoning_effort_and_a_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = _build_llm("openai/gpt-4o-mini", None, None, None, None, "medium")
    assert "reasoning_effort" not in llm._query_params
    err = capsys.readouterr().err
    assert "--reasoning-effort medium is not sent" in err
    assert "gpt-4o-mini" in err


def test_reasoning_models_of_other_providers_get_it() -> None:
    llm = _build_llm("anthropic/claude-sonnet-4-5", None, None, None, None, "high")
    assert llm._query_params["reasoning_effort"] == "high"


def test_copilot_receives_the_effort_and_off_sends_nothing() -> None:
    llm = _build_llm("copilot:gpt-5", None, None, None, None, "high")
    assert llm._query_params["reasoning_effort"] == "high"
    off = _build_llm("copilot:gpt-5", None, None, None, None, "off")
    assert "reasoning_effort" not in off._query_params


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, tmp_path):
    seen: list[str | None] = []

    def fake_build(
        model,
        api_base,
        llm_timeout=None,
        api_key=None,
        max_tokens=None,
        reasoning_effort=None,
    ):
        seen.append(reasoning_effort)
        return object()

    def idle(*a, **k):
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "_build_llm", fake_build)
    monkeypatch.setattr(_cli, "generate", idle)
    monkeypatch.setattr(_cli, "improve", idle)
    monkeypatch.setattr(
        _cli,
        "pipeline",
        lambda *a, **k: PipelineResult(stages=[], stage_names=[], script_name="p.py"),
    )
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "none")
    (tmp_path / "s.py").write_text("x = 1\n")
    return seen


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_passes_default_and_overrides_to_the_backend(
    command: str, built, tmp_path
) -> None:
    if command == "generate":
        base = ["generate", "spec", "-o", str(tmp_path / "o.py")]
    elif command == "improve":
        base = ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")]
    else:
        specs = tmp_path / "specs"
        specs.mkdir()
        (specs / "00-a.md").write_text("a")
        base = ["pipeline", str(specs), "-o", str(tmp_path / "p.py")]
    main([*base, "--no-progress"])
    main([*base, "--no-progress", "--reasoning-effort", "low"])
    main([*base, "--no-progress", "--reasoning-effort", "high"])
    main([*base, "--no-progress", "--reasoning-effort", "off"])
    assert built == ["medium", "low", "high", "off"]
