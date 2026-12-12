"""``generate`` / ``improve``: the loop, driven by a scripted model, in both modes."""

from __future__ import annotations

import json

import pytest

import jaz
from jaz.forge import Constraints, generate, improve, write_script, write_tests
from jaz.llm import LLMResponse, MockLLM

from .conftest import BUGGY, FIXED, TESTS, fenced, ret

# --- generate, agent mode -------------------------------------------------------------


def test_generate_passes_first_try(fake):
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    result = generate("add two ints", llm=model.llm, mode="agent")
    assert result.passed and result.status == "passed"
    assert [it.phase for it in result.iterations] == ["generate"]
    assert model.kinds() == ["write_script", "write_tests"]
    assert result.files() == {"script.py": FIXED, "test_script.py": TESTS}


def test_generate_repairs_from_feedback(fake):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(FIXED),
    )
    seen = []
    result = generate("add two ints", llm=model.llm, on_iteration=seen.append)
    assert result.passed
    assert [it.phase for it in result.iterations] == ["generate", "repair"]
    assert seen == result.iterations
    assert not result.iterations[0].passed and result.iterations[1].passed
    assert result.candidate.script == FIXED
    # pytest failed, so the tests were reviewed first, then the script was fixed.
    assert model.kinds() == [
        "write_script",
        "write_tests",
        "repair_tests",
        "repair_script",
    ]
    # The failure, with pytest's assertion detail, reached the model, plus the old script.
    repair_prompt = model.prompts("repair_script")[0]
    assert "assert -1 == 5" in repair_prompt
    assert "return a - b" in repair_prompt


def test_repair_skips_the_test_review_when_pytest_passed(fake):
    # A smoke-run failure is a script problem: only the script is revised.
    crashing = FIXED.replace("print(add(2, 3))", "raise RuntimeError('boom')")
    model = fake(
        write_script=ret(crashing), write_tests=ret(TESTS), repair_script=ret(FIXED)
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed
    assert model.kinds() == ["write_script", "write_tests", "repair_script"]
    assert "RuntimeError: boom" in model.prompts("repair_script")[0]


def test_generate_stops_at_max_iterations_and_keeps_history(fake):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(BUGGY),
    )
    result = generate("add two ints", llm=model.llm, max_iterations=3, mode="agent")
    assert result.status == "max_iterations" and not result.passed
    assert len(result.iterations) == 3
    assert all(
        it.report is not None and not it.report.passed for it in result.iterations
    )
    assert result.candidate.script == BUGGY
    assert "failed: pytest" in result.summary()


def test_calls_budget_stops_the_run(fake):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(BUGGY),
    )
    result = generate(
        "add", llm=model.llm, max_iterations=10, calls_budget=3, mode="agent"
    )
    assert result.status == "budget_exhausted"
    assert "budget" in result.error.lower()
    assert len(model.calls) == 3


def test_cost_budget_counts_reported_cost():
    replies = iter([ret(BUGGY), ret(TESTS)] + [ret(BUGGY)] * 20)
    llm = MockLLM(
        lambda m: LLMResponse(
            content=next(replies), prompt_tokens=1, completion_tokens=1, cost_usd=0.4
        )
    )
    result = generate("add", llm=llm, max_iterations=10, cost_budget=1.0, mode="agent")
    assert result.status == "budget_exhausted"


def test_missing_llm_config_raises_immediately():
    with pytest.raises(ValueError, match="No LLM is configured"):
        generate("x")


def test_llm_error_stops_with_status():
    from jaz.exceptions import AuthenticationError

    def boom(messages):
        raise AuthenticationError("bad key")

    for mode in ("agent", "direct"):
        result = generate("x", llm=MockLLM(boom), mode=mode)
        assert result.status == "llm_error" and "bad key" in result.error
        assert result.candidate is None and result.files() == {}


def test_constraints_reach_the_prompt_via_scope(fake):
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    generate(
        "add",
        llm=model.llm,
        mode="agent",
        constraints=Constraints(
            python_version="3.12", allowed_dependencies=["requests"]
        ),
    )
    prompt = model.prompts("write_script")[0]
    assert "Target Python version: 3.12" in prompt
    assert "standard library plus only: requests" in prompt


def test_self_check_tool_is_bound_and_usable(fake):
    code = (
        f"r = run_checks({BUGGY!r}, {TESTS!r})\nassert not r.passed\nreturn {FIXED!r}"
    )
    model = fake(write_script=code, write_tests=ret(TESTS))
    result = generate("add", llm=model.llm, self_check=True, mode="agent")
    assert result.passed
    assert "run_checks(script, tests)" in model.prompts("write_script")[0]


def test_uses_globally_configured_llm(fake):
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    with jaz.ConfigOverride(llm=model.llm):
        assert generate("add").passed


def test_custom_script_name_flows_to_tests_name(fake):
    tests = TESTS.replace("import script", "import adder").replace(
        "script.add", "adder.add"
    )
    model = fake(write_script=ret(FIXED), write_tests=ret(tests))
    result = generate("add", llm=model.llm, script_name="adder.py")
    assert result.passed
    assert set(result.files()) == {"adder.py", "test_adder.py"}


def test_bad_arguments_rejected():
    llm = MockLLM(lambda m: "return ''")
    with pytest.raises(ValueError):
        generate("x", script_name="my-script.py", llm=llm)
    with pytest.raises(ValueError, match="mode"):
        generate("x", llm=llm, mode="turbo")  # type: ignore[arg-type]


def test_save_history(fake, tmp_path):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(FIXED),
    )
    result = generate("add", llm=model.llm)
    root = result.save_history(tmp_path / "hist")
    assert (root / "iteration_01_generate" / "script.py").read_text() == BUGGY
    assert (
        "assert -1 == 5" in (root / "iteration_01_generate" / "report.txt").read_text()
    )
    assert (root / "iteration_02_repair" / "script.py").read_text() == FIXED
    data = json.loads((root / "history.json").read_text())
    assert data["status"] == "passed" and len(data["iterations"]) == 2
    assert data["iterations"][0]["mode"] == "agent"


def test_write_script_and_write_tests_helpers(fake):
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    with jaz.ConfigOverride(llm=model.llm):
        assert write_script("add") == FIXED
        assert write_tests("add", FIXED) == TESTS


# --- generate, direct mode ------------------------------------------------------------


def test_direct_mode_uses_plain_completions_and_extracts_the_block(fake):
    model = fake(
        write_script=fenced(BUGGY, "Sure! Here is the script you asked for:"),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED, "The bug was the sign.") + "\nHope that helps!",
    )
    result = generate("add two ints", llm=model.llm, mode="direct")
    assert result.passed
    assert {it.mode for it in result.iterations} == {"direct"}
    assert result.candidate.script == FIXED
    # No REPL boilerplate in a direct prompt; the report is a section of the message.
    first = model.prompts("write_script")[0]
    assert "REPL" not in first and "```python" in first
    assert "assert -1 == 5" in model.prompts("repair_script")[0]
    assert len(model.calls) == 4  # one chat completion per step: no agent turns


def test_direct_mode_reply_without_code_is_a_failed_iteration(fake):
    model = fake(write_script=["", fenced(FIXED)], write_tests=fenced(TESTS))
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed
    assert result.iterations[0].error and "no code" in result.iterations[0].error
    assert any("no usable code" in h for h in result.hints)


def test_direct_mode_calls_budget(fake):
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(BUGGY),
    )
    result = generate(
        "add", llm=model.llm, mode="direct", max_iterations=10, calls_budget=5
    )
    assert result.status == "budget_exhausted"
    assert len(model.calls) == 5


# --- mode selection ---------------------------------------------------------------------


class _LocalLooking(MockLLM):
    """A MockLLM that carries an ``api_base`` like a LiteLLM pointed at LM Studio."""

    _query_params = {"api_base": "http://localhost:1234/v1"}  # noqa: RUF012


def test_auto_picks_direct_for_local_backends_and_agent_otherwise(fake):
    local = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    result = generate("add", llm=_LocalLooking(local))
    assert result.passed and result.iterations[0].mode == "direct"

    hosted = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    result = generate("add", llm=hosted.llm)
    assert result.passed and result.iterations[0].mode == "agent"


def test_looks_local_recognises_routes():
    from jaz.forge._direct import looks_local
    from jaz.llm import LiteLLM

    assert looks_local(
        LiteLLM(model="openai/llama-3.1-8b-instruct", api_base="http://h:1/v1")
    )
    assert looks_local(LiteLLM(model="ollama/qwen2.5-coder:1.5b"))
    assert looks_local(LiteLLM(model="lm_studio/foo"))
    assert not looks_local(LiteLLM(model="openai/gpt-5-mini"))
    assert not looks_local(LiteLLM(model="anthropic/claude-sonnet-4-5"))


# --- the failure patterns small models showed in agent mode ------------------------------


def test_import_attempt_is_coached_not_fatal(fake):
    model = fake(
        write_script=["import re\nreturn 'x'", ret(FIXED)], write_tests=ret(TESTS)
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed
    # Turn 2 of the script step carried the REPL's error AND a concrete instruction.
    second_turn = model.prompts("write_script")[1]
    assert "forbidden in the REPL" in second_turn
    assert "imports are NOT available in the REPL" in second_turn
    assert "return source" in second_turn


def test_compile_call_is_coached(fake):
    model = fake(
        write_script=["c = compile('x = 1', 'f', 'exec')\nreturn c", ret(FIXED)],
        write_tests=ret(TESTS),
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed
    second_turn = model.prompts("write_script")[1]
    assert "name 'compile' is not defined" in second_turn
    assert (
        "`compile`, `exec`, `eval`" in second_turn
        and "do not exist in the REPL" in second_turn
    )


def test_raise_is_turned_back_into_a_turn(fake):
    # What the 8B model did: gave up with `raise Exception("Cannot import modules in the REPL")`.
    model = fake(
        write_script=[
            "raise Exception('Cannot import modules in the REPL')",
            ret(FIXED),
        ],
        write_tests=ret(TESTS),
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed and len(result.iterations) == 1
    assert "do not `raise`" in model.prompts("write_script")[1]


def test_never_returning_is_capped_and_hinted(fake):
    model = fake(write_script="print('thinking...')", write_tests=ret(TESTS))
    result = generate(
        "add", llm=model.llm, mode="agent", max_agent_turns=3, max_iterations=2
    )
    assert result.status == "max_iterations"
    assert all(it.error and "No return value" in it.error for it in result.iterations)
    assert any("--mode direct" in h for h in result.hints)
    # Each failed step used exactly the turn cap, not 15.
    assert len(model.calls) == 6
    # The second attempt was told what went wrong.
    assert "previous_attempt_problem" in model.prompts("write_script")[3]


def test_auto_falls_back_to_direct_after_an_agent_failure(fake):
    class Both:
        """Agent-style reply while asked as an agent; fenced reply when asked directly."""

        def __init__(self):
            self.n = 0

        def __call__(self, messages):
            text = "\n".join(str(m.get("content", "")) for m in messages)
            self.n += 1
            direct = "exactly ONE fenced block" in text
            if "Write a complete Python script" in text:
                return fenced(FIXED) if direct else "print('stuck')"
            return fenced(TESTS) if direct else ret(TESTS)

    both = Both()
    result = generate("add", llm=MockLLM(both), max_agent_turns=2)
    assert result.passed
    assert [it.mode for it in result.iterations] == ["agent", "direct"]
    assert result.iterations[0].error
    assert any("switched to direct" in h for h in result.hints)


def test_syntax_warnings_from_repl_code_are_captured_not_printed(fake, recwarn):
    # Non-raw `\w` in model-written REPL code makes the REPL's compile warn on stderr.
    model = fake(write_script="s = 'a\\w+'\nreturn s + ''\n", write_tests=ret(TESTS))
    result = generate("add", llm=model.llm, mode="agent", max_iterations=1)
    assert not [w for w in recwarn.list if issubclass(w.category, SyntaxWarning)]
    assert any("invalid escape sequence" in w for w in result.repl_warnings)


def test_prose_around_a_code_block_in_agent_reply_is_unwrapped(fake):
    model = fake(
        write_script=ret("Here you go:\n```python\n" + FIXED + "```\nEnjoy!"),
        write_tests=ret(TESTS),
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed and result.candidate.script.strip() == FIXED.strip()


# --- improve ---------------------------------------------------------------------------

IMPROVED = (
    FIXED
    + '''

def sub(a: int, b: int) -> int:
    """Return a minus b."""
    return a - b
'''
)
IMPROVED = IMPROVED.replace(
    '\n\nif __name__ == "__main__":\n    print(add(2, 3))\n', ""
)
IMPROVED += '\n\nif __name__ == "__main__":\n    print(add(2, 3))\n'
EXTRA = "import script\n\n\ndef test_sub() -> None:\n    assert script.sub(5, 3) == 2\n"


@pytest.mark.parametrize("mode", ["agent", "direct"])
def test_improve_keeps_locked_tests_and_adds_new_ones(fake, mode):
    wrap = ret if mode == "agent" else fenced
    model = fake(improve_script=wrap(IMPROVED), improve_tests=wrap(EXTRA))
    result = improve(FIXED, TESTS, goal="add a sub function", llm=model.llm, mode=mode)
    assert result.passed, result.summary()
    assert [it.phase for it in result.iterations] == ["improve"]
    assert result.files() == {"script.py": IMPROVED, "test_script_extra.py": EXTRA}
    prompt = model.prompts("improve_script")[0]
    assert "add a sub function" in prompt and "script.add(2, 3) == 5" in prompt


def test_improve_rejects_a_change_that_breaks_locked_tests(fake):
    model = fake(
        improve_script=[ret(BUGGY), ret(IMPROVED)],
        improve_tests=[ret("# no new tests"), ret(EXTRA)],
    )
    result = improve(FIXED, TESTS, goal="add sub", llm=model.llm, mode="agent")
    assert result.passed, result.summary()
    assert [it.phase for it in result.iterations] == ["improve", "repair"]
    assert "assert -1 == 5" in str(result.iterations[0].report)
    assert "assert -1 == 5" in model.prompts("improve_script")[1]


def test_improve_cannot_cheat_by_editing_locked_tests(fake):
    weak = "def test_add() -> None:\n    assert True\n"
    model = fake(improve_script=ret(BUGGY), improve_tests=ret(weak))
    result = improve(FIXED, TESTS, llm=model.llm, max_iterations=2, mode="agent")
    assert result.status == "max_iterations"


def test_improve_without_tests_characterizes_first(fake):
    wrong = TESTS.replace("== 5", "== 6")
    model = fake(
        characterize=ret(wrong),
        fix_characterization=ret(TESTS),
        improve_script=ret(IMPROVED),
        improve_tests=ret(EXTRA),
    )
    result = improve(FIXED, goal="add sub", llm=model.llm, mode="agent")
    assert result.passed, result.summary()
    assert [it.phase for it in result.iterations] == ["baseline", "baseline", "improve"]
    assert result.generated_locked_tests == {"test_script.py": TESTS}
    assert result.files() == {
        "script.py": IMPROVED,
        "test_script_extra.py": EXTRA,
        "test_script.py": TESTS,
    }


def test_improve_characterization_pins_the_original_even_if_buggy(fake):
    pinned = TESTS.replace("== 5", "== -1")
    model = fake(
        characterize=ret(pinned),
        improve_script=ret(BUGGY),
        improve_tests=ret("# no new tests"),
    )
    result = improve(BUGGY, llm=model.llm, max_iterations=3, mode="agent")
    assert result.iterations[0].passed and result.passed
    assert result.candidate.tests == ""  # `# no new tests` -> no extra module content


def test_syntax_error_in_the_tests_file_sends_the_tests_back_for_repair(fake):
    broken_tests = "import script\n\n\ndef test_add() -> None:\n    assert script.add(2, 3) == 5 +\n"
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced(broken_tests),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed
    assert "repair_tests" in model.kinds()
    assert "test_script.py" in model.prompts("repair_tests")[0]


# --- best-so-far -------------------------------------------------------------------------

SYNTAX_BROKEN = "def add(a, b):\n    return {a: b]\n"


def test_repairs_start_from_the_best_candidate_not_the_latest(fake):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=[ret(SYNTAX_BROKEN), ret(FIXED)],
    )
    result = generate("add", llm=model.llm, mode="agent")
    assert result.passed
    assert [it.passed for it in result.iterations] == [False, False, True]
    assert result.iterations[1].report.score > result.iterations[0].report.score
    # Round 3 repaired round 1's script (the best), not round 2's syntax error.
    third = model.prompts("repair_script")[1]
    assert "return a - b" in third and "{a: b]" not in third
    assert "Attempt #2 made things worse" in third and "fixing attempt #1" in third


def test_failed_run_returns_the_best_candidate_not_the_last(fake):
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(SYNTAX_BROKEN),
    )
    result = generate("add", llm=model.llm, mode="direct", max_iterations=3)
    assert result.status == "max_iterations"
    assert result.candidate.script == BUGGY and result.best_index == 1
    assert "best candidate so far: #1" in result.summary()
    # ...and every later round was still repairing the best one.
    assert all("return a - b" in p for p in model.prompts("repair_script"))


def test_write_failed_writes_the_best_candidate(fake, tmp_path):
    from jaz.forge._cli import main

    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(SYNTAX_BROKEN),
    )
    out = tmp_path / "script.py"
    code = main(
        [
            "generate",
            "add",
            "-o",
            str(out),
            "--mode",
            "direct",
            "--max-iterations",
            "3",
            "--write-failed",
        ],
        llm=model.llm,
    )
    assert code == 1 and out.read_text() == BUGGY


def test_report_score_orders_failures_by_severity():
    from jaz.forge import CheckResult, RunReport

    def rep(*failed):
        return RunReport(
            [CheckResult(name=n, passed=False, output=o) for n, o in failed]
        )

    assert rep().score == 0
    syntax = rep(("syntax", "x"))
    imports = rep(("imports", "x"))
    smoke_pytest = rep(("smoke", ""), ("pytest", "2 failed"))
    pytest_one = rep(("pytest", "1 failed, 4 passed"))
    lint = rep(("ruff", "x"))
    assert (
        syntax.score
        > imports.score
        > smoke_pytest.score
        > pytest_one.score
        > lint.score
        > 0
    )


def test_advisory_lint_does_not_block_a_passing_candidate(fake):
    pytest.importorskip("ruff")
    # An unused local: ruff reports it (F841) but only fixes it with --unsafe-fixes, so the
    # safe autofix leaves it and the finding stays advisory.
    untidy = FIXED + "\n\ndef _helper() -> None:\n    unused = 1\n"
    model = fake(write_script=fenced(untidy), write_tests=fenced(TESTS))
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed and len(result.iterations) == 1
    assert "F841" in str(result.iterations[0].report)
    strict = generate(
        "add", llm=model.llm, mode="direct", strict_lint=True, max_iterations=1
    )
    assert not strict.passed


def test_argparse_cli_needing_a_file_passes_the_loop_without_run_args(fake):
    from .test_runner import ARGPARSE_CLI, CLI_TESTS

    model = fake(write_script=fenced(ARGPARSE_CLI), write_tests=fenced(CLI_TESTS))
    result = generate("tool", llm=model.llm, mode="direct", script_name="tool.py")
    assert result.passed
    # The model was told how the smoke run starts the script.
    assert "python <script> --help" in model.prompts("write_script")[0]


def test_failed_smoke_feedback_reaches_the_model(fake):
    from .test_runner import ARGPARSE_CLI, CLI_TESTS

    model = fake(
        write_script=fenced(ARGPARSE_CLI),
        write_tests=fenced(CLI_TESTS),
        repair_script=fenced(ARGPARSE_CLI),
    )
    result = generate(
        "tool",
        llm=model.llm,
        mode="direct",
        script_name="tool.py",
        max_iterations=2,
        constraints=Constraints(smoke_args=[]),
    )
    assert not result.passed
    p = model.prompts("repair_script")[0]
    assert (
        "command: python tool.py" in p
        and "exit code: 2" in p
        and "arguments are required" in p
    )


def test_raw_replies_are_kept_in_the_history_for_diagnosis(fake, tmp_path):
    reply = fenced(BUGGY, "Here you go:")
    model = fake(
        write_script=reply,
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.iterations[0].replies[0] == reply
    root = result.save_history(tmp_path / "h")
    assert (
        "Here you go:" in (root / "iteration_01_generate" / "replies.txt").read_text()
    )
    assert (
        "replies"
        not in json.loads((root / "history.json").read_text())["iterations"][0]
    )
