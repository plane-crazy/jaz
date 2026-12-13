"""``--max-tokens`` (default 10000; 0 = the provider's own default)."""

from __future__ import annotations

import pytest

from jaz.forge import ForgeResult, PipelineResult, _cli
from jaz.forge._cli import DEFAULT_MAX_TOKENS, _build_llm, build_parser, main

MODEL = "openai/llama-3.1-8b-instruct"
COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


@pytest.mark.parametrize("command", list(COMMANDS))
def test_default_is_10000_for_every_command(command: str) -> None:
    args = build_parser().parse_args(COMMANDS[command])
    assert args.max_tokens == 10_000 == DEFAULT_MAX_TOKENS


def test_flag_overrides_and_zero_means_unlimited() -> None:
    p = build_parser()
    assert p.parse_args(["generate", "x", "--max-tokens", "8192"]).max_tokens == 8192
    assert p.parse_args(["generate", "x", "--max-tokens", "0"]).max_tokens == 0


@pytest.mark.parametrize("bad", ["-1", "-10000", "abc", "1.5"])
def test_bad_values_are_rejected_with_a_clear_error(
    bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["generate", "x", "--max-tokens", bad])
    assert exc.value.code == 2
    assert "--max-tokens" in capsys.readouterr().err


def test_max_tokens_reaches_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert _build_llm(MODEL, None, None, None, 8192)._query_params["max_tokens"] == 8192
    default = _build_llm(MODEL, None, None, None, DEFAULT_MAX_TOKENS)
    assert default._query_params["max_tokens"] == 10_000
    # Not given at all (older callers) and 0 both leave the provider's default alone.
    assert "max_tokens" not in _build_llm(MODEL, None)._query_params
    assert "max_tokens" not in _build_llm(MODEL, None, None, None, 0)._query_params


def test_copilot_backend_ignores_max_tokens_with_a_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = _build_llm("copilot:gpt-5", None, None, None, 10_000)
    assert "max_tokens" not in llm._query_params
    assert (
        "--max-tokens is not supported by the Copilot backend"
        in capsys.readouterr().err
    )


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Record the ``max_tokens`` the CLI hands to ``_build_llm``; no model is called."""
    seen: list[int | None] = []

    def fake_build(
        model,
        api_base,
        llm_timeout=None,
        api_key=None,
        max_tokens=None,
        reasoning_effort=None,
    ):
        seen.append(max_tokens)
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


def run(command: str, tmp_path, *extra: str) -> None:
    if command == "generate":
        argv = ["generate", "spec", "-o", str(tmp_path / "o.py")]
    elif command == "improve":
        argv = ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")]
    else:
        specs = tmp_path / "specs"
        specs.mkdir(exist_ok=True)
        (specs / "00-a.md").write_text("a")
        argv = ["pipeline", str(specs), "-o", str(tmp_path / "p.py")]
    main([*argv, "--no-progress", *extra])


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_passes_the_default_and_overrides_to_the_backend(
    command: str, built, tmp_path
) -> None:
    run(command, tmp_path)
    run(command, tmp_path, "--max-tokens", "8192")
    run(command, tmp_path, "--max-tokens", "0")
    assert built == [10_000, 8192, 0]
