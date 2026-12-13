"""A separate model for the ``--review`` spec audit (``--review-model`` / ``--review-api-base``)."""

from __future__ import annotations

import json

import pytest

from jaz.exceptions import BadRequestError, NotFoundError
from jaz.forge import ForgeResult, PipelineResult, _cli, generate, improve
from jaz.forge._cli import _build_llm, build_parser, main

from .conftest import FIXED, TESTS, FakeModel, fenced

REVIEWER = "openai/devstral-small"
MAIN = "openai/openai/gpt-oss-20b"
BASE = "http://localhost:1234/v1"
COMMON = {"mode": "direct", "lint": False, "max_iterations": 4}
COMMANDS = {
    "generate": ["generate", "spec"],
    "improve": ["improve", "s.py"],
    "pipeline": ["pipeline", "specs", "-o", "o.py"],
}


def model(**replies) -> FakeModel:
    base = {
        "write_script": fenced(FIXED),
        "write_tests": fenced(TESTS),
        "review": "PASS",
    }
    return FakeModel(**{**base, **replies})


# --- API ---------------------------------------------------------------------------------------


def test_review_goes_to_the_review_model_and_main_steps_keep_the_main_model() -> None:
    main_m, reviewer = model(), model()
    r = generate(
        "add",
        llm=main_m.llm,
        review=True,
        review_llm=reviewer.llm,
        review_model_label=REVIEWER,
        **COMMON,
    )
    assert r.passed
    assert "review" not in main_m.kinds()
    assert reviewer.kinds() == ["review"]
    assert {"write_script", "write_tests"} <= set(main_m.kinds())
    reviewed = [it for it in r.iterations if it.review_model]
    assert reviewed and all(it.review_model == REVIEWER for it in reviewed)
    assert f"[reviewed by {REVIEWER}]" in r.summary()


def test_improve_can_use_a_review_model() -> None:
    from .test_review import BUG, SCRIPT_V2

    replies = {
        "improve_script": fenced(SCRIPT_V2),
        "improve_tests": fenced("# no new tests\n"),
        "repair_script": fenced(SCRIPT_V2),
    }
    main_m = model(**replies)
    reviewer = model(review=[BUG, "PASS"])
    r = improve(
        FIXED,
        TESTS,
        goal="document add",
        llm=main_m.llm,
        review=True,
        review_llm=reviewer.llm,
        review_model_label=REVIEWER,
        **COMMON,
    )
    assert r.passed, r.summary()
    assert "review" not in main_m.kinds()
    assert reviewer.kinds() == ["review"]


def test_defaults_unchanged_review_uses_the_main_model() -> None:
    m = model()
    r = generate("add", llm=m.llm, review=True, **COMMON)
    assert m.kinds().count("review") == 1
    assert all(it.review_model is None for it in r.iterations)
    assert "reviewed by" not in r.summary()


def test_review_calls_count_against_the_shared_call_budget() -> None:
    main_m, reviewer = model(), model(review="- bug")
    generate(
        "add",
        llm=main_m.llm,
        review=True,
        review_llm=reviewer.llm,
        review_model_label=REVIEWER,
        calls_budget=3,
        **COMMON,
    )
    # two writes on the main model plus one review on the reviewer exhaust 3 calls
    assert len(main_m.calls) + len(reviewer.calls) <= 3
    assert reviewer.kinds() == ["review"]


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError("Error code: 400 - model 'devstral-small' not found"),
        NotFoundError("Error code: 404 - model not found"),
    ],
)
def test_missing_review_model_degrades_with_a_hint_naming_it(error: Exception) -> None:
    class Missing:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, messages: list) -> str:
            self.calls += 1
            raise error

    from jaz.llm import MockLLM

    missing = Missing()
    main_m = model()
    r = generate(
        "add",
        llm=main_m.llm,
        review=True,
        review_llm=MockLLM(missing),
        review_model_label=REVIEWER,
        **COMMON,
    )
    assert r.passed
    assert missing.calls == 1  # permanent: no retry
    hints = [h for h in r.hints if REVIEWER in h and "skipped" in h]
    assert hints and "downloaded and loadable" in hints[0]


def test_review_model_is_recorded_in_history(tmp_path) -> None:
    main_m, reviewer = model(), model()
    r = generate(
        "add",
        llm=main_m.llm,
        review=True,
        review_llm=reviewer.llm,
        review_model_label=REVIEWER,
        **COMMON,
    )
    r.save_history(tmp_path / "h")
    data = json.loads((tmp_path / "h" / "history.json").read_text())
    assert any(it.get("review_model") == REVIEWER for it in data["iterations"])


# --- CLI ---------------------------------------------------------------------------------------


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("JAZ_FORGE_MODEL", raising=False)
    built: list[tuple] = []
    got: dict = {}

    def fake_build(
        model,
        api_base,
        llm_timeout=None,
        api_key=None,
        max_tokens=None,
        reasoning_effort=None,
    ):
        llm = object()
        built.append((model, api_base, llm_timeout, max_tokens, reasoning_effort, llm))
        return llm

    def record(*a, **k):
        got.update(k)
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "_build_llm", fake_build)
    monkeypatch.setattr(_cli, "generate", record)
    monkeypatch.setattr(_cli, "improve", record)

    def record_pipeline(*a, **k):
        got.update(k)
        return PipelineResult(stages=[], stage_names=[], script_name="p.py")

    monkeypatch.setattr(_cli, "pipeline", record_pipeline)
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "none")
    (tmp_path / "s.py").write_text("x = 1\n")
    return built, got


def args_for(command: str, tmp_path) -> list[str]:
    if command == "generate":
        return ["generate", "spec", "-o", str(tmp_path / "o.py")]
    if command == "improve":
        return ["improve", str(tmp_path / "s.py"), "-o", str(tmp_path / "s.py")]
    specs = tmp_path / "specs"
    specs.mkdir(exist_ok=True)
    (specs / "00-a.md").write_text("a")
    return ["pipeline", str(specs), "-o", str(tmp_path / "p.py")]


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_builds_a_separate_reviewer_without_reasoning_effort(
    command: str, captured, tmp_path
) -> None:
    built, got = captured
    main(
        [
            *args_for(command, tmp_path),
            "--no-progress",
            "--model",
            MAIN,
            "--api-base",
            BASE,
            "--review",
            "2",
            "--review-model",
            REVIEWER,
        ]
    )
    assert len(built) == 2
    assert built[0][0] == MAIN and built[0][4] == "low"
    assert built[1][0] == REVIEWER and built[1][1] == BASE and built[1][4] == "off"
    assert built[1][3] == built[0][3]  # same --max-tokens
    assert got["review_llm"] is built[1][5] and got["llm"] is built[0][5]
    assert got["review_model_label"] == REVIEWER
    assert got["review"] == 2


@pytest.mark.parametrize("command", list(COMMANDS))
def test_cli_defaults_build_no_reviewer(command: str, captured, tmp_path) -> None:
    built, got = captured
    main([*args_for(command, tmp_path), "--no-progress", "--model", MAIN, "--review"])
    assert len(built) == 1
    assert "review_llm" not in got and "review_model_label" not in got


def test_cli_review_api_base_alone_means_same_model_elsewhere(
    captured, tmp_path
) -> None:
    built, got = captured
    main(
        [
            *args_for("generate", tmp_path),
            "--no-progress",
            "--model",
            MAIN,
            "--api-base",
            BASE,
            "--review",
            "--review-api-base",
            "http://other:1234/v1",
        ]
    )
    assert built[1][0] == MAIN and built[1][1] == "http://other:1234/v1"
    assert built[1][4] == "low"  # same model: keeps --reasoning-effort
    assert got["review_model_label"] == f"{MAIN} @ http://other:1234/v1"


def test_cli_explicit_review_reasoning_effort(captured, tmp_path) -> None:
    built, _ = captured
    main(
        [
            *args_for("generate", tmp_path),
            "--no-progress",
            "--model",
            MAIN,
            "--review",
            "--review-model",
            REVIEWER,
            "--review-reasoning-effort",
            "high",
        ]
    )
    assert built[1][4] == "high"


def test_cli_review_flags_without_review_are_ignored(
    captured, tmp_path, capsys
) -> None:
    built, got = captured
    main(
        [
            *args_for("generate", tmp_path),
            "--no-progress",
            "--model",
            MAIN,
            "--review-model",
            REVIEWER,
        ]
    )
    assert len(built) == 1 and "review_llm" not in got
    assert "only apply with --review" in capsys.readouterr().err


def test_parser_defaults_are_none() -> None:
    for command in COMMANDS.values():
        args = build_parser().parse_args(command)
        assert args.review_model is None
        assert args.review_api_base is None
        assert args.review_reasoning_effort is None


def test_reviewer_backend_keeps_max_tokens_and_drops_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = _build_llm(REVIEWER, BASE, 900.0, None, 10000, "off")
    assert llm._query_params.get("max_tokens") == 10000
    assert "reasoning_effort" not in llm._query_params
