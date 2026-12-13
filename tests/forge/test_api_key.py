"""``jaz-forge --api-key`` and the placeholder key for local servers."""

from __future__ import annotations

import json

import pytest

from jaz.forge import _cli
from jaz.forge._cli import PLACEHOLDER_API_KEY, _build_llm, build_parser

MODEL = "openai/llama-3.1-8b-instruct"
BASE = "http://localhost:1234/v1"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for var in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    # An empty home: no stored /login credential.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("JAZ_HOME", str(tmp_path / ".jaz"))


def key_of(llm) -> str | None:
    return llm._query_params.get("api_key")


def test_explicit_api_key_is_passed_through():
    assert key_of(_build_llm(MODEL, BASE, None, "sk-explicit")) == "sk-explicit"
    assert key_of(_build_llm(MODEL, None, None, "sk-explicit")) == "sk-explicit"


def test_explicit_api_key_beats_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert key_of(_build_llm(MODEL, BASE, None, "sk-explicit")) == "sk-explicit"


def test_api_base_with_env_key_gets_no_placeholder(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    # No api_key is set, so LiteLLM reads the exported one itself.
    assert key_of(_build_llm(MODEL, BASE)) is None


def test_api_base_with_other_provider_env_key_gets_no_placeholder(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    assert key_of(_build_llm("anthropic/claude-sonnet-4-5", BASE)) is None


def test_api_base_with_no_key_anywhere_gets_the_placeholder():
    llm = _build_llm(MODEL, BASE)
    assert key_of(llm) == PLACEHOLDER_API_KEY
    assert llm._query_params["api_base"] == BASE


def test_no_api_base_with_no_key_gets_no_placeholder():
    assert key_of(_build_llm(MODEL, None)) is None


def test_stored_login_key_is_not_clobbered_by_the_placeholder(monkeypatch, tmp_path):
    from jaz import credentials

    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"openai": {"api_key": "sk-stored"}}))
    monkeypatch.setattr(credentials, "credentials_path", lambda: path)
    assert key_of(_build_llm(MODEL, BASE)) is None


def test_cli_flag_parsing_and_plumbing(monkeypatch):
    args = build_parser().parse_args(
        ["generate", "x", "--api-key", "sk-cli", "--api-base", BASE]
    )
    assert args.api_key == "sk-cli"
    assert build_parser().parse_args(["improve", "s.py"]).api_key is None

    seen = {}

    def fake_build(
        model,
        api_base,
        llm_timeout=None,
        api_key=None,
        max_tokens=None,
        reasoning_effort=None,
    ):
        seen.update(api_key=api_key, api_base=api_base)
        raise SystemExit(0)

    monkeypatch.setattr(_cli, "_build_llm", fake_build)
    with pytest.raises(SystemExit):
        _cli.main(
            ["generate", "x", "--model", MODEL, "--api-base", BASE, "--api-key", "k"]
        )
    assert seen == {"api_key": "k", "api_base": BASE}
