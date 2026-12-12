"""Reliability upgrades: ruff autofix, smarter test repair, lean pytest output."""

from __future__ import annotations

import pytest

from jaz.forge import (
    CheckResult,
    RunReport,
    _forge,
    _runner,
    generate,
    improve,
    run_checks,
)
from jaz.forge._forge import (
    _only_tests_lint,
    _pytest_signature,
    _repeat_note,
    _tests_suspect,
)
from jaz.forge._runner import autofix_sources
from jaz.forge._types import Candidate, Iteration

from .conftest import BUGGY, FIXED, TESTS, fenced

pytest.importorskip("ruff")

UNTIDY_SCRIPT = FIXED.replace(
    '"""Add two numbers."""', '"""Add two numbers."""\nimport sys\nimport os'
)
UNTIDY_TESTS = "import sys\nimport pytest\n" + TESTS
WRONG_TESTS = TESTS.replace("== 5", "== 6")


def failed(name: str, output: str) -> CheckResult:
    return CheckResult(name=name, passed=False, output=output, returncode=1)


def report(*checks: CheckResult) -> RunReport:
    return RunReport(checks=list(checks))


# --- 1. ruff --fix ---------------------------------------------------------------------


def test_autofix_sources_removes_unused_and_sorts_imports():
    fixed = autofix_sources(
        {"a.py": "import sys\nimport os\nprint(os.name)\n", "b.py": "x = 1\n"}
    )
    assert fixed == {"a.py": "import os\n\nprint(os.name)\n"}  # b.py unchanged: absent


def test_autofix_sources_sorts_imports():
    fixed = autofix_sources(
        {"a.py": "import sys\nimport os\nprint(os.name, sys.argv)\n"}
    )
    assert fixed["a.py"].startswith("import os\nimport sys\n")


def test_autofix_sources_never_applies_unsafe_fixes():
    unsafe = "def f() -> None:\n    unused = 1\n"  # F841's fix is unsafe
    assert autofix_sources({"a.py": unsafe}) == {}


def test_autofix_sources_skips_files_that_do_not_compile():
    assert autofix_sources({"a.py": "import os\ndef (:\n"}) == {}


def test_autofix_sources_without_ruff_does_nothing(monkeypatch):
    monkeypatch.setattr(_runner, "_tool_command", lambda module, python: None)
    assert autofix_sources({"a.py": "import os\n"}) == {}


def test_autofix_sources_survives_a_ruff_that_cannot_run(monkeypatch):
    monkeypatch.setattr(
        _runner, "_tool_command", lambda module, python: ["/no/such/ruff"]
    )
    assert autofix_sources({"a.py": "import os\n"}) == {}


def test_generate_writes_the_autofixed_script_and_tests(fake):
    model = fake(write_script=fenced(UNTIDY_SCRIPT), write_tests=fenced(UNTIDY_TESTS))
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed and len(result.iterations) == 1
    files = result.files()
    assert (
        "import sys" not in files["script.py"] and "import os" not in files["script.py"]
    )
    assert "import sys" not in files["test_script.py"]
    assert "import pytest" not in files["test_script.py"]
    # What was judged is what is written: no leftover F401 findings.
    assert "F401" not in str(result.iterations[0].report)
    assert "F401" not in str(result.candidate)


def test_generate_without_ruff_keeps_the_candidate_as_written(fake, monkeypatch):
    monkeypatch.setattr(_runner, "_tool_command", lambda module, python: None)
    model = fake(write_script=fenced(UNTIDY_SCRIPT), write_tests=fenced(TESTS))
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed and result.candidate.script == UNTIDY_SCRIPT


def test_lint_false_does_not_autofix(fake):
    model = fake(write_script=fenced(UNTIDY_SCRIPT), write_tests=fenced(TESTS))
    result = generate("add", llm=model.llm, mode="direct", lint=False)
    assert result.candidate.script == UNTIDY_SCRIPT


@pytest.fixture
def seen_by_ruff(monkeypatch):
    """Record which file names each autofix call was handed, delegating to the real thing."""
    calls: list[dict[str, str]] = []
    real = _forge.autofix_sources

    def spy(files, **kwargs):
        calls.append(dict(files))
        return real(files, **kwargs)

    monkeypatch.setattr(_forge, "autofix_sources", spy)
    return calls


def test_improve_never_autofixes_locked_tests(fake, seen_by_ruff):
    locked = UNTIDY_TESTS  # unused + unsorted imports: ruff WOULD change it
    extra = "import os\n\n\ndef test_sub() -> None:\n    assert True\n"
    model = fake(improve_script=fenced(UNTIDY_SCRIPT), improve_tests=fenced(extra))
    result = improve(FIXED, locked, llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    handed = {name for call in seen_by_ruff for name in call}
    assert handed == {"script.py", "test_script_extra.py"}  # never test_script.py
    assert "test_script.py" not in result.files()  # the locked file is not rewritten
    # The model's own files were tidied.
    assert "import os" not in result.candidate.script
    assert "import os" not in result.candidate.tests


def test_improve_baseline_does_not_touch_the_original_script(fake, seen_by_ruff):
    original = UNTIDY_SCRIPT
    model = fake(
        characterize=fenced(UNTIDY_TESTS),
        improve_script=fenced(UNTIDY_SCRIPT),
        improve_tests=fenced("# no new tests"),
    )
    result = improve(original, llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    baseline = result.iterations[0]
    assert baseline.phase == "baseline" and baseline.candidate.script == original
    assert "script.py" not in seen_by_ruff[0]  # only the characterization tests
    # The characterization tests, now locked for the improve phase, are the tidied ones.
    assert "import sys" not in result.generated_locked_tests["test_script.py"]


# --- 2. smarter test repair --------------------------------------------------------------


def test_empty_test_file_fails_pytest_with_a_clear_message():
    result = run_checks(FIXED, "x = 1\n")
    check = next(c for c in result.checks if c.name == "pytest")
    assert not check.passed and check.returncode == 5
    assert "no `test_*` functions" in check.output
    assert not result.passed


def test_empty_test_suite_triggers_repair_tests(fake):
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced("x = 1\n"),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    assert "repair_tests" in model.kinds()
    assert "no `test_*` functions" in model.prompts("repair_tests")[0]


def test_tests_suspect_for_test_file_lint_and_type_errors():
    name = "test_script.py"
    ruff_tests = report(failed("ruff", f"{name}:3:5: F821 Undefined name `x`"))
    mypy_tests = report(failed("mypy", f'{name}:4: error: Name "y" is not defined'))
    ruff_script = report(failed("ruff", "script.py:3:5: F821 Undefined name `x`"))
    mypy_script = report(failed("mypy", "script.py:4: error: bad"))
    assert _tests_suspect(ruff_tests, name) and _tests_suspect(mypy_tests, name)
    assert not _tests_suspect(ruff_script, name)
    assert not _tests_suspect(mypy_script, name)
    assert not _tests_suspect(None, name)
    assert _tests_suspect(report(failed("pytest", "1 failed")), name)


def test_only_tests_lint_needs_every_finding_in_the_tests_file():
    name = "test_script.py"
    only = report(failed("ruff", f"{name}:1:1: F401 a\n{name}:2:1: F841 b"))
    mixed = report(failed("ruff", f"{name}:1:1: F401 a\nscript.py:2:1: F841 b"))
    other = report(failed("pytest", "1 failed"), failed("ruff", f"{name}:1:1: F401 a"))
    assert _only_tests_lint(only, name)
    assert not _only_tests_lint(mixed, name)
    assert not _only_tests_lint(other, name)
    assert not _only_tests_lint(report(), name)


# F841 (unused local) is reported but not auto-fixed, and fails only under strict lint.
LINTY_TESTS = TESTS + "\n\ndef test_unused() -> None:\n    unused = 1\n"


def test_test_file_lint_failure_triggers_repair_tests_and_spares_the_script(fake):
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced(LINTY_TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(BUGGY),  # would break the script if it ever ran
    )
    result = generate("add", llm=model.llm, mode="direct", strict_lint=True)
    assert result.passed, result.summary()
    first = result.iterations[0]
    assert [c.name for c in first.report.failed] == ["ruff"]
    assert model.kinds() == ["write_script", "write_tests", "repair_tests"]
    assert result.candidate.script == FIXED


def test_test_file_real_lint_error_triggers_repair_tests(fake):
    # F821 is a real error, failing even without strict lint.
    bad_tests = TESTS + "\n\ndef test_name() -> None:\n    assert undefined_name\n"
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced(bad_tests),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    assert "repair_tests" in model.kinds()


def test_pytest_signature_uses_failing_node_ids():
    out = "...\nFAILED test_script.py::test_add - assert 5 == 6\n1 failed in 0.02s"
    assert _pytest_signature(report(failed("pytest", out))) == {
        "test_script.py::test_add"
    }
    assert _pytest_signature(report()) == frozenset()


def _it(index: int, rep: RunReport) -> Iteration:
    return Iteration(
        index=index, phase="repair", candidate=Candidate("s", "t"), report=rep
    )


def test_repeat_note_needs_two_identical_pytest_failures():
    a = report(failed("pytest", "FAILED test_script.py::test_add - x\n1 failed in 1s"))
    b = report(failed("pytest", "FAILED test_script.py::test_add - y\n1 failed in 2s"))
    c = report(failed("pytest", "FAILED test_script.py::test_other - y\n1 failed"))
    assert _repeat_note([_it(1, a)]) is None
    assert _repeat_note([_it(1, a), _it(2, c)]) is None
    note = _repeat_note([_it(1, a), _it(2, b)])
    assert note and "#1 and #2" in note and "same way" in note


def test_the_same_pytest_failure_twice_tells_repair_tests_to_suspect_the_tests(fake):
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced(WRONG_TESTS),
        # Rewrites the tests but keeps the same wrong expectation twice, then fixes it.
        repair_tests=[fenced(WRONG_TESTS), fenced(WRONG_TESTS), fenced(TESTS)],
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    first, second, third = model.prompts("repair_tests")
    marker = "failed pytest in exactly the same way"
    assert marker not in first  # only one failed round so far
    assert marker in second and marker in third
    assert len(result.iterations) == 4


def test_improve_repeat_failure_reaches_improve_tests_and_locks_stay(fake):
    wrong_extra = (
        "import script\n\n\ndef test_x() -> None:\n    assert script.add(1, 1) == 3\n"
    )
    good_extra = wrong_extra.replace("== 3", "== 2")
    model = fake(
        improve_script=fenced(FIXED),
        improve_tests=[
            fenced(wrong_extra),
            fenced(wrong_extra),
            fenced(wrong_extra),
            fenced(good_extra),
        ],
    )
    result = improve(FIXED, TESTS, llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    prompts = model.prompts("improve_tests")
    assert "exactly the same way" in prompts[-1]
    assert "exactly the same way" not in prompts[1]
    assert "test_script.py" not in result.files()
    assert set(result.files()) == {"script.py", "test_script_extra.py"}


# --- 3. lean pytest output --------------------------------------------------------------


def test_pytest_runs_with_short_tracebacks():
    tests = (
        "import script\n\n\ndef test_x() -> None:\n"
        "    earlier_line_of_the_test = 1\n"
        "    assert script.add(1, 1) == earlier_line_of_the_test + 5\n"
    )
    out = next(c for c in run_checks(FIXED, tests).checks if c.name == "pytest").output
    assert "assert 2 ==" in out  # the failure is there...
    assert (
        "earlier_line_of_the_test = 1" not in out
    )  # ...without the whole function body


def test_oversized_pytest_output_is_truncated_but_keeps_the_summary():
    noise = "\n".join(f"line {i} of a very long traceback" for i in range(2000))
    summary = (
        "=========================== short test summary info "
        "============================\nFAILED test_script.py::test_add - boom\n"
        "1 failed in 0.1s"
    )
    text = str(failed("pytest", f"HEAD OF OUTPUT\n{noise}\n{summary}"))
    assert len(text) < 7_500
    assert "[... truncated" in text
    assert "HEAD OF OUTPUT" in text
    assert text.endswith("1 failed in 0.1s")
    assert "FAILED test_script.py::test_add - boom" in text


def test_truncation_keeps_a_long_summary_block_whole():
    fails = "\n".join(f"FAILED test_script.py::test_{i} - boom" for i in range(80))
    out = "x" * 20_000 + "\n=== short test summary info ===\n" + fails + "\n80 failed"
    text = str(failed("pytest", out))
    assert "FAILED test_script.py::test_0 - boom" in text
    assert "FAILED test_script.py::test_79 - boom" in text


def test_a_real_run_with_enormous_failure_output_keeps_the_verdict():
    tests = (
        "import script\n\n\ndef test_x() -> None:\n"
        "    print('padding ' * 20000)\n"
        "    assert script.add(1, 1) == 3\n"
    )
    report_ = run_checks(FIXED, tests)
    text = str(next(c for c in report_.checks if c.name == "pytest"))
    assert "[... truncated" in text and len(text) < 7_500
    assert "FAILED test_script.py::test_x" in text


# --- 4. cross-platform test-writing guidance ---------------------------------------------


@pytest.mark.parametrize(
    "kind", ["write_tests", "repair_tests", "improve_tests", "characterize"]
)
def test_test_prompts_ask_for_cross_platform_paths(kind):
    from jaz.forge import _prompts

    task = _prompts.TASKS[kind]
    assert "tmp_path" in task and "pathlib.Path" in task and "os.path.join" in task
    assert "Windows and Linux" in task


@pytest.mark.parametrize(
    "kind",
    [
        "write_tests",
        "repair_tests",
        "improve_tests",
        "characterize",
        "fix_characterization",
    ],
)
def test_test_prompts_ask_for_genuine_negative_and_filter_fixtures(kind):
    from jaz.forge import _prompts

    task = _prompts.TASKS[kind]
    assert "negative, boundary and filter-exclusion fixtures" in task
    assert "passing trivially" in task
    assert "equal byte" in task
    assert "the filter itself is what excludes them" in task
