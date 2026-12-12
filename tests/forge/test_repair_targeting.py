"""Which repair steps run: extra-test repair after a rollback, and no test repair for failures
that are plainly the script's."""

from __future__ import annotations

import pytest

from jaz.forge import CheckResult, PhaseEvent, RunReport, generate, improve
from jaz.forge._forge import _base, _pytest_blame, _tests_at_fault, _tests_suspect
from jaz.forge._types import Candidate, Iteration

from .conftest import FIXED, TESTS, FakeModel, fenced

pytest.importorskip("ruff")

SCRIPT = "dupfinder.py"
TESTS_NAME = "test_dupfinder_02_fs_context.py"
LOCKED = ["test_dupfinder.py", "test_dupfinder_01_walk.py"]


def blame(output: str) -> list[str]:
    return _pytest_blame(output, SCRIPT, TESTS_NAME, LOCKED)


def pytest_out(*sections: tuple[str, str]) -> str:
    body = "".join(f"{'_' * 20} {name} {'_' * 20}\n{text}" for name, text in sections)
    return f"{'=' * 30} FAILURES {'=' * 30}\n{body}{'=' * 20} short test summary info {'=' * 20}\n"


NAME_ERROR = (
    "test_main",
    (
        "test_dupfinder_02_fs_context.py:10: in test_main\n    dupfinder.main([])\n"
        "dupfinder.py:5: in main\n    sys.exit(0)\n"
        "E   NameError: name 'sys' is not defined\n"
    ),
)
MKDIR_ERROR = (
    "test_hidden",
    (
        "test_dupfinder_02_fs_context.py:84: in test_hidden\n    hidden2.parent.mkdir()\n"
        "/usr/lib/python3.12/pathlib.py:1311: in mkdir\n    os.mkdir(self, mode)\n"
        "E   FileExistsError: [Errno 17] File exists: '/tmp/x/.hidden'\n"
    ),
)
ASSERT_IN_TESTS = (
    "test_count",
    (
        "test_dupfinder_02_fs_context.py:20: in test_count\n    assert dupfinder.count() == 3\n"
        "E   assert 2 == 3\n"
    ),
)
ASSERT_IN_LOCKED = (
    "test_old",
    (
        "test_dupfinder.py:7: in test_old\n    assert dupfinder.old() == 1\nE   assert 0 == 1\n"
    ),
)
WRONG_CALL_IN_TESTS = (
    "test_call",
    (
        "test_dupfinder_02_fs_context.py:30: in test_call\n    dupfinder.scan(1, 2, 3)\n"
        "E   TypeError: scan() takes 1 positional argument but 3 were given\n"
    ),
)
COLLECT_ERROR = (
    "ERROR collecting test_dupfinder_02_fs_context.py",
    (
        "test_dupfinder_02_fs_context.py:3: in <module>\n    import nonexistent_helper\n"
        "E   ModuleNotFoundError: No module named 'nonexistent_helper'\n"
    ),
)
SCRIPT_IMPORT_ERROR = (
    "ERROR collecting test_dupfinder_02_fs_context.py",
    (
        "test_dupfinder_02_fs_context.py:1: in <module>\n    import dupfinder\n"
        "dupfinder.py:4: in <module>\n    x = undefined_thing\n"
        "E   NameError: name 'undefined_thing' is not defined\n"
    ),
)


def check(name: str, output: str) -> CheckResult:
    return CheckResult(name=name, passed=False, output=output, returncode=1)


def rep(*checks: CheckResult) -> RunReport:
    return RunReport(checks=list(checks))


def suspect(*checks: CheckResult, force: bool = False) -> bool:
    return _tests_suspect(rep(*checks), TESTS_NAME, SCRIPT, LOCKED, force=force)


# --- where a pytest failure was raised ------------------------------------------------------


def test_blame_follows_the_deepest_project_frame() -> None:
    assert blame(pytest_out(NAME_ERROR)) == ["script"]
    assert blame(pytest_out(MKDIR_ERROR)) == ["test-lib"]
    assert blame(pytest_out(ASSERT_IN_TESTS)) == ["test"]
    assert blame(pytest_out(WRONG_CALL_IN_TESTS)) == ["test"]
    assert blame(pytest_out(ASSERT_IN_LOCKED)) == ["locked"]
    assert blame(pytest_out(COLLECT_ERROR)) == ["test"]
    assert blame(pytest_out(SCRIPT_IMPORT_ERROR)) == ["script"]
    assert blame(pytest_out(NAME_ERROR, MKDIR_ERROR)) == ["script", "test-lib"]


def test_blame_without_a_traceback_is_unknown_and_captured_output_is_ignored() -> None:
    assert blame("no tests ran\n") == []
    noisy = (
        "test_x",
        "E   RuntimeError: boom\n",
    )
    assert blame(pytest_out(noisy)) == ["unknown"]
    captured = (
        "test_y",
        (
            "dupfinder.py:5: in main\n    pass\nE   NameError: x\n"
            "----------------------------- Captured stdout call -----------------------------\n"
            "test_dupfinder_02_fs_context.py:1: printed by the script, not a frame\n"
        ),
    )
    assert blame(pytest_out(captured)) == ["script"]


# --- when the tests are repaired --------------------------------------------------------------


def test_script_side_failures_do_not_repair_the_tests() -> None:
    assert not suspect(check("pytest", pytest_out(NAME_ERROR)))
    assert not suspect(check("pytest", pytest_out(SCRIPT_IMPORT_ERROR)))
    assert not suspect(check("pytest", pytest_out(ASSERT_IN_LOCKED)))
    assert not suspect(check("smoke", "Traceback ...\nNameError: name 'sys'"))
    assert not suspect(check("syntax", f"{SCRIPT}:3:1: invalid syntax"))
    assert not suspect(check("imports", "disallowed import: requests"))
    assert not suspect(check("ruff", f"{SCRIPT}:4:5: F821 Undefined name `sys`"))
    assert not suspect(check("mypy", f'{SCRIPT}:4: error: Name "sys" is not defined'))
    assert not suspect(
        check("smoke", "x"),
        check("pytest", pytest_out(NAME_ERROR)),
        check("ruff", f"{SCRIPT}:4:5: F821 a"),
        check("mypy", f"{SCRIPT}:4: error: b"),
    )


def test_failures_in_the_tests_still_repair_them() -> None:
    assert suspect(check("pytest", pytest_out(MKDIR_ERROR)))
    assert suspect(check("pytest", pytest_out(ASSERT_IN_TESTS)))
    assert suspect(check("pytest", pytest_out(WRONG_CALL_IN_TESTS)))
    assert suspect(check("pytest", pytest_out(COLLECT_ERROR)))
    assert suspect(check("pytest", "no tests ran"))  # nothing to go by: be safe
    assert suspect(check("pytest", pytest_out(NAME_ERROR, MKDIR_ERROR)))
    assert suspect(check("ruff", f"{TESTS_NAME}:3:5: F821 Undefined name `x`"))
    assert suspect(check("mypy", f"{TESTS_NAME}:4: error: bad"))
    assert suspect(check("syntax", f"{TESTS_NAME}:3:1: invalid syntax"))


def test_the_same_script_side_failure_twice_repairs_the_tests_too() -> None:
    failing = check("pytest", pytest_out(NAME_ERROR))
    assert not suspect(failing)
    assert suspect(failing, force=True)


def test_without_a_script_name_every_pytest_failure_is_suspect() -> None:
    r = rep(check("pytest", pytest_out(NAME_ERROR)))
    assert _tests_suspect(r, TESTS_NAME)


def test_tests_at_fault_means_a_library_error_raised_by_the_tests_alone() -> None:
    def at_fault(*checks: CheckResult) -> bool:
        return _tests_at_fault(rep(*checks), TESTS_NAME, SCRIPT, LOCKED)

    assert at_fault(check("pytest", pytest_out(MKDIR_ERROR)))
    assert at_fault(check("ruff", f"{TESTS_NAME}:3:5: F821 x"))
    assert at_fault(
        check("pytest", pytest_out(MKDIR_ERROR)), check("mypy", f"{TESTS_NAME}:1: e")
    )
    assert not at_fault(
        check("pytest", pytest_out(ASSERT_IN_TESTS))
    )  # may be the script
    assert not at_fault(check("pytest", pytest_out(NAME_ERROR, MKDIR_ERROR)))
    assert not at_fault(check("pytest", "no tests ran"))
    assert not at_fault(check("pytest", pytest_out(MKDIR_ERROR)), check("smoke", "x"))
    assert not at_fault(
        check("pytest", pytest_out(MKDIR_ERROR)), check("mypy", f"{SCRIPT}:1: e")
    )
    assert not _tests_at_fault(None, TESTS_NAME, SCRIPT, LOCKED)


def it(index: int, report: RunReport) -> Iteration:
    return Iteration(
        index=index,
        phase="repair",
        candidate=Candidate(script=f"s{index}", tests=f"t{index}"),
        report=report,
    )


def test_base_is_the_best_attempt_unless_only_the_latest_tests_are_wrong() -> None:
    mypy_only = it(1, rep(check("mypy", f"{SCRIPT}:1: error: x")))
    tests_broke = it(2, rep(check("pytest", pytest_out(MKDIR_ERROR))))
    script_broke = it(2, rep(check("pytest", pytest_out(NAME_ERROR))))
    args = (TESTS_NAME, SCRIPT, LOCKED)
    assert _base([mypy_only, tests_broke], *args) is tests_broke
    assert _base([mypy_only, script_broke], *args) is mypy_only  # rollback as before
    assert _base([mypy_only], *args) is mypy_only
    assert _base([], *args) is None


# --- improve(): the editable tests are repaired after a rollback ------------------------------

S0 = '''"""Arithmetic."""


def add(a: int, b: int) -> int:
    """Return a plus b."""
    return a + b


def sub(a: int, b: int) -> int:
    """Return a minus b."""
    return a - b


def ensure(p):
    """Do nothing."""
    return p


if __name__ == "__main__":
    print(add(2, 3))
'''
# Attempt 1: sound except for a ruff error (F821) in a helper.
S_LINT = S0.replace(
    "\n\nif __name__",
    '\n\ndef helper():\n    """Broken."""\n    return undefined_name\n\n\nif __name__',
)
# Attempt 2: lint fixed, and ensure() now creates the parent directory.
S_FIXED = S0.replace(
    "    return p\n", "    p.parent.mkdir(parents=True, exist_ok=True)\n    return p\n"
)
T_LOCKED = (
    "import script\n\n\ndef test_add() -> None:\n    assert script.add(2, 3) == 5\n"
)
T_BUG = (
    "import script\n\n\ndef test_ensure(tmp_path) -> None:\n"
    '    p = tmp_path / "d" / "f"\n    script.ensure(p)\n    p.parent.mkdir()\n'
    "    assert script.sub(5, 3) == 2\n"
)
T_FIX = T_BUG.replace("p.parent.mkdir()", "p.parent.mkdir(exist_ok=True)")


def test_improve_repairs_the_extra_tests_when_a_rolled_back_attempt_broke_them() -> (
    None
):
    """Regression: attempt 1 (best score: only a lint finding) is the base of every repair, so
    only its report was consulted; attempt 2 fixed the lint but its test failure (the extra
    tests' own mistake) was never seen, and the extra tests were never repaired."""
    model = FakeModel(
        improve_script=[fenced(S_LINT), fenced(S_FIXED)],
        improve_tests=[fenced(T_BUG), fenced(T_FIX)],
    )
    result = improve(
        S0.replace("    return a - b", "    return a - b"),
        {"test_script.py": T_LOCKED},
        goal="add ensure",
        llm=model.llm,
        mode="direct",
        max_iterations=6,
        extra_tests_name="test_script_01_ensure.py",
    )
    assert result.passed, result.summary()
    assert [i.index for i in result.iterations] == [1, 2, 3]
    assert model.kinds() == [
        "improve_script",
        "improve_tests",  # iteration 1
        "improve_script",  # iteration 2: only a lint finding to fix
        "improve_tests",  # iteration 3: the test mistake is seen and repaired ...
    ]  # ... and the sound script is left alone
    assert result.candidate is not None
    assert result.candidate.script == S_FIXED
    assert result.candidate.tests == T_FIX
    assert result.generated_locked_tests == {}  # locked tests untouched, none added
    assert "mkdir()" in model.prompts("improve_tests")[1]  # it saw the failing line


def test_a_repeated_test_failure_repairs_the_script_too() -> None:
    model = FakeModel(
        improve_script=[fenced(S_LINT), fenced(S_FIXED), fenced(S_FIXED)],
        improve_tests=[fenced(T_BUG)],  # never fixes it
    )
    result = improve(
        S0,
        {"test_script.py": T_LOCKED},
        goal="add ensure",
        llm=model.llm,
        mode="direct",
        max_iterations=5,
        extra_tests_name="test_script_01_ensure.py",
    )
    assert not result.passed
    kinds = model.kinds()
    assert kinds[:4] == [
        "improve_script",
        "improve_tests",
        "improve_script",
        "improve_tests",
    ]
    # Once the same failure repeats, the script is reworked as well as the tests.
    assert kinds[4:6] == ["improve_tests", "improve_script"]


def test_improve_does_not_repair_extra_tests_for_a_locked_test_failure() -> None:
    from .conftest import BUGGY

    model = FakeModel(
        improve_script=[fenced(BUGGY), fenced(FIXED)],
        improve_tests=fenced("# no new tests\n"),
    )
    result = improve(
        BUGGY,
        {"test_script.py": TESTS},
        goal="x",
        llm=model.llm,
        mode="direct",
        max_iterations=4,
    )
    assert result.passed, result.summary()
    # The first round writes the extra tests; the locked failure is then fixed in the script.
    assert model.kinds() == ["improve_script", "improve_tests", "improve_script"]


# --- generate(): script-side failures skip the test repair ------------------------------------

NO_SYS_SCRIPT = '''"""Exit with a code."""

import argparse


def run(code: int) -> int:
    """Return the exit code."""
    if code < 0:
        sys.exit(2)
    return code


def main() -> None:
    """Entry point."""
    argparse.ArgumentParser().parse_args()


if __name__ == "__main__":
    main()
'''
SYS_SCRIPT = NO_SYS_SCRIPT.replace("import argparse", "import argparse\nimport sys")
T_SYS = (
    "import pytest\nimport script\n\n\ndef test_run() -> None:\n    assert script.run(3) == 3\n\n\n"
    "def test_negative() -> None:\n    with pytest.raises(SystemExit):\n        script.run(-1)\n"
)


def test_generate_skips_repairing_tests_for_a_failure_inside_the_script() -> None:
    model = FakeModel(
        write_script=fenced(NO_SYS_SCRIPT),
        write_tests=fenced(T_SYS),
        repair_script=fenced(SYS_SCRIPT),
        repair_tests=fenced(T_SYS),
    )
    result = generate("exit codes", llm=model.llm, mode="direct", lint=False)
    assert result.passed, result.summary()
    first = result.iterations[0].report
    assert first is not None and "NameError" in str(first)
    assert model.kinds() == ["write_script", "write_tests", "repair_script"]


def test_generate_still_repairs_tests_for_an_assertion_in_the_tests() -> None:
    wrong = TESTS.replace("== 5", "== 6")
    model = FakeModel(
        write_script=fenced(FIXED),
        write_tests=fenced(wrong),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct", lint=False)
    assert result.passed
    assert model.kinds()[:3] == ["write_script", "write_tests", "repair_tests"]


def test_generate_repairs_only_the_tests_for_a_library_error_in_the_tests() -> None:
    bug = (
        "import script\n\n\ndef test_add(tmp_path) -> None:\n    tmp_path.mkdir()\n"
        "    assert script.add(2, 3) == 5\n"
    )
    model = FakeModel(
        write_script=fenced(FIXED),
        write_tests=fenced(bug),
        repair_tests=fenced(bug.replace("mkdir()", "mkdir(exist_ok=True)")),
        repair_script=fenced("raise SystemExit('the script must not be reworked')"),
    )
    result = generate("add", llm=model.llm, mode="direct", lint=False)
    assert result.passed, result.summary()
    assert model.kinds() == ["write_script", "write_tests", "repair_tests"]


def test_generate_repairs_the_tests_when_a_script_side_failure_repeats() -> None:
    model = FakeModel(
        write_script=fenced(NO_SYS_SCRIPT),
        write_tests=fenced(T_SYS),
        repair_script=[
            fenced(NO_SYS_SCRIPT),
            fenced(NO_SYS_SCRIPT),
            fenced(SYS_SCRIPT),
        ],
        repair_tests=fenced(T_SYS),
    )
    result = generate(
        "exit codes", llm=model.llm, mode="direct", lint=False, max_iterations=5
    )
    assert result.passed, result.summary()
    # Round 2 repairs only the script; the identical failure then makes the tests suspect too.
    assert model.kinds() == [
        "write_script",
        "write_tests",
        "repair_script",
        "repair_tests",
        "repair_script",
        "repair_tests",
        "repair_script",
    ]
    assert "exactly the same way" in model.prompts("repair_tests")[0]


# --- the progress label of a rolled-back repair -----------------------------------------------


def test_repair_labels_name_the_attempt_that_was_rolled_back_to() -> None:
    labels: list[str] = []
    broke = NO_SYS_SCRIPT.replace(
        "import argparse", "import argparse\nimport sys"
    ).replace("return code", "return code + undefined_name")
    lint_only = SYS_SCRIPT.replace(
        "\n\ndef main", "\n\ndef helper():\n    return undefined_name\n\n\ndef main"
    )
    model = FakeModel(
        write_script=fenced(lint_only),  # attempt 1: tests pass, only ruff fails
        write_tests=fenced(T_SYS),
        repair_script=[fenced(broke), fenced(SYS_SCRIPT)],
        repair_tests=fenced(T_SYS),
    )

    def on_phase(e: PhaseEvent) -> None:
        labels.append(e.label)

    result = generate(
        "exit codes", llm=model.llm, mode="direct", on_phase=on_phase, max_iterations=4
    )
    assert result.passed, result.summary()
    repairs = [label for label in labels if label.startswith("repairing")]
    # Round 2 repairs the latest (= best) attempt; round 3 starts again from attempt 1, the
    # best one, although attempt 2 is the latest: the label says so.
    assert repairs[0] == "repairing script (after failed ruff)"
    assert repairs[1] == "repairing script (after failed ruff in attempt #1)"
