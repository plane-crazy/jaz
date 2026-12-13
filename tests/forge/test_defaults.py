"""Defaults: --max-calls 30, --max-iterations 10, --llm-timeout 900."""

from __future__ import annotations

import inspect

import pytest

from jaz.forge import DEFAULT_MAX_CALLS, generate, improve
from jaz.forge._cli import DEFAULT_LLM_TIMEOUT, _build_llm, build_parser

MODEL = "openai/llama-3.1-8b-instruct"


def parsed(*extra: str):
    return build_parser().parse_args(["generate", "spec", *extra])


def test_cli_defaults():
    args = parsed()
    assert args.max_calls == 30
    assert args.max_iterations == 10
    assert args.llm_timeout == 900.0
    assert DEFAULT_LLM_TIMEOUT == 900.0
    improve_args = build_parser().parse_args(["improve", "s.py"])
    assert (
        improve_args.max_calls,
        improve_args.max_iterations,
        improve_args.llm_timeout,
    ) == (30, 10, 900.0)


def test_cli_flags_still_override_the_defaults():
    args = parsed("--max-calls", "5", "--max-iterations", "3", "--llm-timeout", "60")
    assert (args.max_calls, args.max_iterations, args.llm_timeout) == (5, 3, 60.0)
    assert parsed("--max-calls", "0").max_calls == 0  # unlimited
    assert parsed("--llm-timeout", "0").llm_timeout == 0  # provider default


def test_api_defaults():
    assert DEFAULT_MAX_CALLS == 30
    for fn in (generate, improve):
        params = inspect.signature(fn).parameters
        assert params["calls_budget"].default == 30
        assert params["max_iterations"].default == 10


def test_llm_timeout_default_reaches_the_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = _build_llm(MODEL, None, parsed().llm_timeout)
    assert llm._query_params.get("timeout") == 900.0
    plain = _build_llm(MODEL, None, 0)
    assert "timeout" not in plain._query_params


@pytest.fixture
def seen(monkeypatch):
    from jaz.forge import ForgeResult, _cli

    got: dict[str, object] = {}

    def fake_generate(spec, **kwargs):
        got.update(kwargs)
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "generate", fake_generate)
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "none")
    return got


def test_cli_passes_the_default_call_budget_and_lets_zero_mean_unlimited(
    seen, tmp_path
):
    from jaz.forge._cli import main

    main(["generate", "add", "-o", str(tmp_path / "s.py")], llm=object())  # type: ignore[arg-type]
    assert seen["calls_budget"] == 30 and seen["max_iterations"] == 10
    main(
        ["generate", "add", "-o", str(tmp_path / "s.py"), "--max-calls", "0"],
        llm=object(),
    )  # type: ignore[arg-type]
    assert seen["calls_budget"] is None
