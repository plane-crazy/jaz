"""``generate`` / ``improve``: the loop, driven by a scripted model."""

from __future__ import annotations

import json

import pytest

import jaz
from jaz.forge import Constraints, generate, improve, write_script, write_tests
from jaz.llm import LLMResponse, MockLLM

from .conftest import BUGGY, FIXED, TESTS, ret, ret_candidate


def test_generate_passes_first_try(fake):
    model = fake(script=ret(FIXED), tests=ret(TESTS))
    result = generate("add two ints", llm=model.llm)
    assert result.passed and result.status == "passed"
    assert [it.phase for it in result.iterations] == ["generate"]
    assert model.kinds() == ["script", "tests"]
    assert result.files() == {"script.py": FIXED, "test_script.py": TESTS}


def test_generate_repairs_from_feedback(fake):
    model = fake(
        script=ret(BUGGY), tests=ret(TESTS), repair=ret_candidate(FIXED, TESTS, "sign")
    )
    seen = []
    result = generate("add two ints", llm=model.llm, on_iteration=seen.append)
    assert result.passed
    assert [it.phase for it in result.iterations] == ["generate", "repair"]
    assert seen == result.iterations
    assert not result.iterations[0].passed and result.iterations[1].passed
    assert result.candidate.script == FIXED and result.candidate.notes == "sign"
    # The failure, with pytest's assertion detail, reached the model.
    repair_prompt = "\n".join(str(m["content"]) for m in model.calls[-1][1])
    assert "assert -1 == 5" in repair_prompt
    assert "return a - b" in repair_prompt  # the previous candidate, readable


def test_generate_stops_at_max_iterations_and_keeps_history(fake):
    model = fake(
        script=ret(BUGGY), tests=ret(TESTS), repair=ret_candidate(BUGGY, TESTS)
    )
    result = generate("add two ints", llm=model.llm, max_iterations=3)
    assert result.status == "max_iterations" and not result.passed
    assert len(result.iterations) == 3
    assert all(
        it.report is not None and not it.report.passed for it in result.iterations
    )
    assert result.candidate.script == BUGGY  # last produced candidate
    assert "failed: pytest" in result.summary()


def test_calls_budget_stops_the_run(fake):
    model = fake(
        script=ret(BUGGY), tests=ret(TESTS), repair=ret_candidate(BUGGY, TESTS)
    )
    result = generate("add two ints", llm=model.llm, max_iterations=10, calls_budget=3)
    assert result.status == "budget_exhausted"
    assert "BudgetPoolExhaustedError" in result.error
    assert len(model.calls) == 3


def test_cost_budget_counts_reported_cost():
    replies = iter([ret(BUGGY), ret(TESTS)] + [ret_candidate(BUGGY, TESTS)] * 10)
    llm = MockLLM(
        lambda m: LLMResponse(
            content=next(replies), prompt_tokens=1, completion_tokens=1, cost_usd=0.4
        )
    )
    result = generate("add two ints", llm=llm, max_iterations=10, cost_budget=1.0)
    assert result.status == "budget_exhausted"


def test_agent_error_is_a_failed_iteration_not_a_crash(fake):
    model = fake(script=["raise ValueError('cannot')", ret(FIXED)], tests=ret(TESTS))
    result = generate("add two ints", llm=model.llm, max_agent_turns=1)
    assert result.passed
    assert result.iterations[0].error and result.iterations[0].candidate is None
    assert result.iterations[1].phase == "generate"  # nothing to repair yet: start over


def test_missing_llm_config_raises_immediately():
    with pytest.raises(ValueError, match="No LLM is configured"):
        generate("x")


def test_llm_error_stops_with_status(fake):
    from jaz.exceptions import AuthenticationError

    def boom(messages):
        raise AuthenticationError("bad key")

    result = generate("x", llm=MockLLM(boom))
    assert result.status == "llm_error" and "bad key" in result.error
    assert result.candidate is None and result.files() == {}


def test_constraints_reach_the_prompt_via_scope(fake):
    model = fake(script=ret(FIXED), tests=ret(TESTS))
    generate(
        "add",
        llm=model.llm,
        constraints=Constraints(
            python_version="3.12", allowed_dependencies=["requests"]
        ),
    )
    prompt = "\n".join(str(m["content"]) for m in model.calls[0][1])
    assert "Target Python version: 3.12" in prompt
    assert "standard library plus only: requests" in prompt


def test_self_check_tool_is_bound_and_usable(fake):
    # The agent calls run_checks itself, sees the failure, then returns the fixed version.
    code = (
        f"r = run_checks({BUGGY!r}, {TESTS!r})\nassert not r.passed\nreturn {FIXED!r}"
    )
    model = fake(script=code, tests=ret(TESTS))
    result = generate("add", llm=model.llm, self_check=True)
    assert result.passed
    assert "run_checks(script, tests)" in "\n".join(
        str(m["content"]) for m in model.calls[0][1]
    )


def test_uses_globally_configured_llm(fake):
    model = fake(script=ret(FIXED), tests=ret(TESTS))
    with jaz.ConfigOverride(llm=model.llm):
        assert generate("add").passed


def test_custom_script_name_flows_to_tests_name(fake):
    tests = TESTS.replace("import script", "import adder").replace(
        "script.add", "adder.add"
    )
    model = fake(script=ret(FIXED), tests=ret(tests))
    result = generate("add", llm=model.llm, script_name="adder.py")
    assert result.passed
    assert set(result.files()) == {"adder.py", "test_adder.py"}


def test_bad_script_name_rejected():
    with pytest.raises(ValueError):
        generate("x", script_name="my-script.py", llm=MockLLM(lambda m: "return ''"))


def test_save_history(fake, tmp_path):
    model = fake(
        script=ret(BUGGY), tests=ret(TESTS), repair=ret_candidate(FIXED, TESTS)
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


def test_write_script_and_write_tests_helpers(fake):
    model = fake(script=ret(FIXED), tests=ret(TESTS))
    with jaz.ConfigOverride(llm=model.llm):
        assert write_script("add") == FIXED
        assert write_tests("add", FIXED) == TESTS


# --- improve -------------------------------------------------------------------------

IMPROVED = FIXED.replace(
    'def add(a: int, b: int) -> int:\n    """Return a plus b."""\n    return a + b\n',
    'def add(a: int, b: int) -> int:\n    """Return a plus b."""\n    return a + b\n\n\n'
    'def sub(a: int, b: int) -> int:\n    """Return a minus b."""\n    return a - b\n',
)
EXTRA = "import script\n\n\ndef test_sub() -> None:\n    assert script.sub(5, 3) == 2\n"


def test_improve_keeps_locked_tests_and_adds_new_ones(fake):
    model = fake(improve=ret_candidate(IMPROVED, EXTRA, "added sub"))
    result = improve(FIXED, TESTS, goal="add a sub function", llm=model.llm)
    assert result.passed, result.summary()
    assert [it.phase for it in result.iterations] == ["improve"]
    # The locked tests are not rewritten; the extra tests go in their own file.
    assert result.files() == {"script.py": IMPROVED, "test_script_extra.py": EXTRA}
    prompt = "\n".join(str(m["content"]) for m in model.calls[0][1])
    assert "add a sub function" in prompt and "script.add(2, 3) == 5" in prompt


def test_improve_rejects_a_change_that_breaks_locked_tests(fake):
    model = fake(improve=[ret_candidate(BUGGY, ""), ret_candidate(IMPROVED, EXTRA)])
    result = improve(FIXED, TESTS, goal="add sub", llm=model.llm)
    assert result.passed
    assert [it.phase for it in result.iterations] == ["improve", "repair"]
    assert "assert -1 == 5" in str(result.iterations[0].report)
    # The repair attempt was shown the failing candidate and its report.
    repair_prompt = "\n".join(str(m["content"]) for m in model.calls[1][1])
    assert "assert -1 == 5" in repair_prompt


def test_improve_cannot_cheat_by_editing_locked_tests(fake):
    # The model "fixes" the bug by weakening tests; the locked file still runs and fails.
    weak = "def test_add() -> None:\n    assert True\n"
    model = fake(improve=ret_candidate(BUGGY, weak))
    result = improve(FIXED, TESTS, llm=model.llm, max_iterations=2)
    assert result.status == "max_iterations"


def test_improve_without_tests_characterizes_first(fake):
    wrong = TESTS.replace("== 5", "== 6")
    model = fake(
        characterize=ret(wrong),
        fix_tests=ret_candidate(FIXED, TESTS),
        improve=ret_candidate(IMPROVED, EXTRA),
    )
    result = improve(FIXED, goal="add sub", llm=model.llm)
    assert result.passed, result.summary()
    assert [it.phase for it in result.iterations] == ["baseline", "baseline", "improve"]
    assert result.generated_locked_tests == {"test_script.py": TESTS}
    assert result.files() == {
        "script.py": IMPROVED,
        "test_script_extra.py": EXTRA,
        "test_script.py": TESTS,
    }


def test_improve_fix_tests_cannot_change_the_script(fake):
    # Even if the model returns a different script while fixing baseline tests, the
    # original script is what the tests are checked against.
    model = fake(
        characterize=ret(TESTS.replace("== 5", "== -1")),
        fix_tests=ret_candidate(FIXED, TESTS.replace("== 5", "== -1")),
        improve=ret_candidate(BUGGY, ""),
    )
    result = improve(BUGGY, llm=model.llm, max_iterations=3)
    assert result.iterations[0].passed  # characterizes the buggy behaviour faithfully
    assert result.passed
