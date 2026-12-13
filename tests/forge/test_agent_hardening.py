"""Agent-mode hardening from a failed local-model run (gpt-oss-20b, dupfinder stage 4):
edit-in-place prompts, give-up handling, the chmod/S103 loop, stall notes and call budgets."""

from __future__ import annotations

import pytest

from jaz.forge import ForgeResult, _prompts, generate, run_checks
from jaz.forge._cli import budget_warnings, build_parser, main
from jaz.forge._coach import hint_for, is_give_up
from jaz.forge._fixes import narrow_chmod_masks
from jaz.forge._runner import security_advice
from jaz.llm import MockLLM

from .conftest import BUGGY, TESTS, FakeModel, ret

B3 = chr(96) * 3


def edit(old: str, new: str) -> str:
    """Agent-mode reply: edit the bound `script` variable in place and return it."""
    return (
        f"new = script.replace({old!r}, {new!r}, 1)\nassert new != script\nreturn new"
    )


def fixed_by_edit() -> str:
    return edit("a - b", "a + b")


# --- prompts -----------------------------------------------------------------------------


def test_edit_rules_only_when_the_file_is_already_bound() -> None:
    edit_rules = _prompts.agent_rules("repair_script", {"script": "x = 1\n"})
    assert "ALREADY a variable" in edit_rules and "script.replace" in edit_rules
    assert "Do NOT\n  retype the whole file" in edit_rules
    assert _prompts.agent_rules("repair_tests", {"tests": "t"}).count("tests.replace")
    assert "extra_tests.replace" in _prompts.agent_rules(
        "improve_tests", {"extra_tests": "t"}
    )
    # nothing to edit yet: the whole-file answer, still without fences or apologies
    for kind, inputs in [
        ("write_script", {"spec": "s"}),
        ("write_tests", {"spec": "s", "script": "x"}),
        ("improve_tests", {"script": "x"}),
        ("repair_script", {"script": "  "}),
    ]:
        rules = _prompts.agent_rules(kind, inputs)
        assert rules == _prompts.AGENT_RULES and "source = r'''" in rules
    assert "apologise or refuse" in _prompts.AGENT_RULES
    assert B3 in _prompts.AGENT_RULES and "never double it" in _prompts.AGENT_RULES


def test_secure_coding_rules_name_the_chmod_masks_the_check_accepts() -> None:
    text = _prompts.TASKS["repair_script"]
    assert "os.chmod" in text and "0o700" in text and "0o755" in text


def test_a_repair_edits_the_bound_script_instead_of_retyping_it(fake) -> None:
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_script=fixed_by_edit(),
        repair_tests=ret(TESTS),
    )
    result = generate("add", llm=model.llm, mode="agent", calls_budget=30)
    assert result.passed, result.summary()
    assert "a + b" in result.candidate.script
    repair = model.prompts("repair_script")[0]
    assert "ALREADY a variable" in repair and "script.replace" in repair
    assert "ALREADY a variable" not in model.prompts("write_script")[0]


# --- give-ups and refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Exception: Not implemented",
        "Exception: Unable to produce a full correct implementation within the given time.",
        "Exception: Unable to produce full updated script within current constraints.",
        "Sorry, I cannot provide the solution in this format.",
        "I\u2019m sorry, but I can\u2019t provide the updated script in this format.",
    ],
)
def test_give_ups_are_recognised(text: str) -> None:
    assert is_give_up(text)


@pytest.mark.parametrize(
    "text",
    ["NameError: name 'x' is not defined", "No return value after 10 REPL iterations"],
)
def test_ordinary_errors_are_not_give_ups(text: str) -> None:
    assert not is_give_up(text)


def test_the_coach_says_what_was_wrong_with_a_reply_that_is_not_code() -> None:
    fence = (
        f'File "<repl_1>", line 1\n    {B3}python\n    ^\nSyntaxError: invalid syntax'
    )
    assert hint_for(fence) == _prompts.COACH_SYNTAX_FENCE
    prose = 'File "<repl_1>", line 1\n    Sorry, I cannot do it\n          ^\nSyntaxError: x'
    assert hint_for(prose) == _prompts.COACH_SYNTAX_PROSE
    triple = (
        "SyntaxError: unterminated triple-quoted string literal (detected at line 526)"
    )
    assert hint_for(triple) == _prompts.COACH_SYNTAX_TRIPLE
    assert hint_for("SyntaxError: invalid syntax") == _prompts.COACH_SYNTAX
    assert hint_for("Exception: Not implemented") == _prompts.COACH_GIVE_UP
    assert "script" in _prompts.COACH_GIVE_UP and ".replace" in _prompts.COACH_GIVE_UP
    assert hint_for("KeyError: 'x'") is None
    assert hint_for("ImportError: Import of module 're' is forbidden") == (
        _prompts.COACH_IMPORT
    )


GIVE_UP = 'raise Exception("Unable to produce full updated script within current constraints.")'


def test_a_step_that_gives_up_is_retried_once_with_a_nudge_to_edit(fake) -> None:
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        # the first invoke raises on all three turns (two are rescued by the coach), the
        # retry gets the nudge and edits the file
        repair_script=[GIVE_UP, GIVE_UP, GIVE_UP, fixed_by_edit()],
        repair_tests=ret(TESTS),
    )
    result = generate("add", llm=model.llm, mode="agent", calls_budget=30)
    assert result.passed, result.summary()
    retry = model.prompts("repair_script")[-1]
    assert "previous_attempt_problem" in retry and "NOT too large" in retry
    assert any("retried once" in h for h in result.hints)
    assert len(result.iterations) == 2  # the give-up cost no iteration


def test_a_step_that_gives_up_twice_fails_once_and_the_run_goes_on(fake) -> None:
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_script=[GIVE_UP] * 6 + [fixed_by_edit()],
        repair_tests=ret(TESTS),
    )
    result = generate(
        "add", llm=model.llm, mode="agent", calls_budget=40, max_iterations=3
    )
    assert (
        result.iterations[1].error and "Unable to produce" in result.iterations[1].error
    )
    assert result.passed, result.summary()


def test_a_stub_reply_is_not_accepted_as_the_script(fake) -> None:
    big = BUGGY + "# padding to look like a real script\n" * 80
    model = fake(
        write_script=ret(big),
        write_tests=ret(TESTS),
        repair_script=[
            ret("# placeholder: a full implementation is needed\n"),
            ret(big),
        ],
        repair_tests=ret(TESTS),
    )
    result = generate(
        "add", llm=model.llm, mode="agent", calls_budget=30, max_iterations=2
    )
    assert "stub or a refusal" in (result.iterations[1].error or "")
    assert result.candidate is not None and result.candidate.script == big


# --- security: the S103 chmod loop -------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("os.chmod(p, 0o755)", "os.chmod(p, 0o744)"),
        ("os.chmod(str(a.b(c)), 0o777)", "os.chmod(str(a.b(c)), 0o744)"),
        ("target.chmod(0o775)", "target.chmod(0o744)"),
        ("os.chmod(p, 0o700)", "os.chmod(p, 0o700)"),
        ("os.chmod(p, 0o644)", "os.chmod(p, 0o644)"),
        ("os.chmod(p, mode)", "os.chmod(p, mode)"),
        ("flags = 0o755", "flags = 0o755"),
    ],
)
def test_chmod_masks_only_get_stricter(source: str, expected: str) -> None:
    out, _ = narrow_chmod_masks(source)
    assert out == expected


def test_a_permissive_chmod_is_narrowed_before_the_security_check(fake) -> None:
    pytest.importorskip("ruff")
    script = (
        BUGGY.replace("a - b", "a + b")
        .replace("import", "import")
        .replace(
            'if __name__ == "__main__":',
            "def make_executable(path: str) -> None:\n"
            '    """Make a file executable."""\n'
            "    import os\n\n    os.chmod(path, 0o755)\n\n\n"
            'if __name__ == "__main__":',
        )
    )
    model = fake(write_script=ret(script), write_tests=ret(TESTS))
    result = generate("add", llm=model.llm, mode="agent", calls_budget=30)
    assert result.passed, result.summary()
    assert "0o744" in result.candidate.script and "0o755" not in result.candidate.script
    assert any("narrowed a chmod mask" in h for h in result.hints)
    assert len(result.iterations) == 1


def test_security_findings_come_with_a_concrete_fix() -> None:
    pytest.importorskip("ruff")
    script = (
        '"""Tool."""\n\nimport os\n\n\n'
        'def f(p: str) -> None:\n    """Chmod."""\n    os.chmod(p, 0o775)\n\n\n'
        'if __name__ == "__main__":\n    print("ok")\n'
    )
    report = run_checks(script, "def test_ok() -> None:\n    assert True\n")
    sec = next(c for c in report.checks if c.name == "security")
    assert not sec.passed and "S103" in sec.output
    assert "How to fix" in sec.output and "0o700" in sec.output
    assert "How to fix" not in security_advice("script.py:1:1: S999 something")


MD5_SCRIPT = BUGGY.replace("a - b", "a + b").replace(
    'if __name__ == "__main__":',
    "def digest(data: bytes) -> str:\n"
    '    """Hash data."""\n'
    "    import hashlib\n\n    return hashlib.md5(data).hexdigest()\n\n\n"
    'if __name__ == "__main__":',
)


def test_a_security_only_failure_gets_a_targeted_note_and_a_stall_escalation(
    fake,
) -> None:
    pytest.importorskip("ruff")
    model = fake(
        write_script=ret(MD5_SCRIPT),
        write_tests=ret(TESTS),
        repair_script=ret(MD5_SCRIPT),  # never fixes it
        repair_tests=ret(TESTS),
    )
    result = generate(
        "add", llm=model.llm, mode="agent", calls_budget=60, max_iterations=5
    )
    assert not result.passed
    repairs = model.prompts("repair_script")
    assert len(repairs) >= 3
    first = repairs[0]
    assert "Only the security check failed" in first and "S324" in first
    assert "return hashlib.md5(data).hexdigest()" in first  # the flagged source line
    assert "survived the last" not in first
    assert "survived the last 3 attempts" in repairs[2]


# --- budgets -----------------------------------------------------------------------------


def test_budget_error_names_the_stage_budget_and_the_calls_before_the_step() -> None:
    calls = {"n": 0}

    def never_returns(messages: list) -> str:
        calls["n"] += 1
        return "x = 1"

    result = generate(
        "add",
        llm=MockLLM(never_returns),
        mode="agent",
        max_agent_turns=3,
        max_iterations=10,
        calls_budget=7,
    )
    assert result.status == "budget_exhausted"
    assert calls["n"] == 7
    assert result.error is not None
    assert "stage LLM-call budget of 7 used up: 6 calls were used before this step" in (
        result.error
    )
    assert "the 1 left for it ran out" in result.error
    assert "made or in flight" not in result.error
    assert result.calls_used == 7 and result.calls_budget == 7
    assert result.calls_wasted == 7
    summary = result.summary()
    assert (
        "LLM calls: 7 of 7 used; 7 of them in agent steps that ended without a result"
        in (summary)
    )
    assert any("ONE stage" in h and "--max-calls" in h for h in result.hints)


def test_an_exhausted_budget_ends_the_stage_before_a_new_step_starts() -> None:
    result = generate(
        "add",
        llm=MockLLM(lambda m: "x = 1"),
        mode="agent",
        max_agent_turns=2,
        max_iterations=10,
        calls_budget=4,
    )
    assert result.status == "budget_exhausted"
    assert "stage LLM-call budget of 4 used up: 4 calls were used before this step" in (
        result.error or ""
    )
    assert len(result.iterations) == 3  # two steps of 2 calls, then the stage ends


def test_summary_without_call_counts_is_unchanged() -> None:
    result = ForgeResult(status="max_iterations", iterations=[], candidate=None)
    assert "LLM calls" not in result.summary()


def parse(*extra: str):
    return build_parser().parse_args(["pipeline", "specs", "-o", "o.py", *extra])


def test_unreachable_iteration_limit_is_warned_about() -> None:
    args = parse("--mode", "agent", "--max-iterations", "1000", "--max-calls", "200")
    [text] = budget_warnings(args)
    assert (
        "--max-iterations 1000 cannot be reached" in text and "--max-calls 200" in text
    )


def test_a_budget_below_iterations_x_steps_x_turns_is_warned_about() -> None:
    args = parse(
        "--mode", "agent", "--max-iterations", "40", "--repl-iterations", "8",
        "--max-calls", "600",
    )  # fmt: skip
    [text] = budget_warnings(args)
    assert "--max-calls 640" in text and "per stage" in text


def test_consistent_or_default_limits_do_not_warn() -> None:
    assert budget_warnings(parse()) == []
    args = parse(
        "--mode", "agent", "--max-iterations", "40", "--repl-iterations", "8",
        "--max-calls", "650",
    )  # fmt: skip
    assert budget_warnings(args) == []
    assert budget_warnings(parse("--mode", "direct", "--max-iterations", "1000")) == []
    assert budget_warnings(parse("--max-calls", "0", "--max-iterations", "1000")) == []


def test_the_command_prints_the_warning_before_running(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaz.forge import _cli

    monkeypatch.setattr(_cli, "_cmd_pipeline", lambda args, llm: 0)
    argv = ["pipeline", "specs", "-o", "o.py", "--mode", "agent"]
    assert main([*argv, "--max-iterations", "1000", "--max-calls", "200"]) == 0
    err = capsys.readouterr().err
    assert err.startswith("warning: --max-iterations 1000 cannot be reached")
    assert main(argv) == 0
    assert "warning" not in capsys.readouterr().err


def test_help_explains_that_max_calls_is_per_stage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pipeline", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "PER STAGE" in out and "--repl-iterations" in out


def test_each_pipeline_stage_gets_its_own_call_budget(tmp_path) -> None:
    """Two stages of two calls each fit in --max-calls 3: the budget is per stage."""
    from jaz.forge import pipeline

    from .conftest import fenced

    s0 = '"""A."""\n\n\ndef add(a: int, b: int) -> int:\n    """Add."""\n    return a + b\n'
    s1 = s0 + '\n\ndef sub(a: int, b: int) -> int:\n    """Sub."""\n    return a - b\n'
    t0 = (
        "import script\n\n\ndef test_add() -> None:\n    assert script.add(2, 3) == 5\n"
    )
    t1 = (
        "import script\n\n\ndef test_sub() -> None:\n    assert script.sub(5, 3) == 2\n"
    )
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "00-a.md").write_text("Write add.")
    (specs / "01-b.md").write_text("Add sub.")
    model = FakeModel(
        write_script=fenced(s0),
        write_tests=fenced(t0),
        improve_script=fenced(s1),
        improve_tests=fenced(t1),
    )
    result = pipeline(
        specs, tmp_path / "out" / "script.py", llm=model.llm, mode="direct",
        lint=False, calls_budget=3, max_iterations=2,
    )  # fmt: skip
    assert result.passed, [s.result.summary() for s in result.stages if s.result]
    assert len(model.calls) == 4  # more than the 3 calls of --max-calls
