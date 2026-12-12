"""``run_checks``: the harness alone, no model."""

from __future__ import annotations

import os

import pytest

from jaz.forge import Constraints, run_checks, scrubbed_env

from .conftest import BUGGY, FIXED, TESTS


def names(report):
    return {c.name: c for c in report.checks}


def test_passing_candidate_passes_every_check():
    report = run_checks(FIXED, TESTS)
    assert report.passed, str(report)
    checks = names(report)
    assert (
        checks["syntax"].passed and checks["smoke"].passed and checks["pytest"].passed
    )
    assert "ALL CHECKS PASSED" in str(report)


def test_failing_test_is_reported_with_its_assertion():
    report = run_checks(BUGGY, TESTS)
    assert not report.passed
    assert [c.name for c in report.failed] == ["pytest"]
    assert "assert -1 == 5" in str(report)


def test_syntax_error_skips_the_rest():
    report = run_checks("def broken(:\n", TESTS)
    checks = names(report)
    assert not checks["syntax"].passed
    assert "script.py:1" in checks["syntax"].output
    assert all(checks[n].skipped for n in ("smoke", "pytest", "ruff", "mypy"))
    assert not report.passed


def test_smoke_run_failure_shows_traceback():
    script = FIXED.replace("print(add(2, 3))", "raise RuntimeError('boom')")
    report = run_checks(script, TESTS)
    smoke = names(report)["smoke"]
    assert not smoke.passed and smoke.returncode == 1
    assert "RuntimeError: boom" in smoke.output


def test_smoke_args_are_passed():
    script = 'import sys\n\nif __name__ == "__main__":\n    sys.exit(0 if sys.argv[1:] == ["--x", "1"] else 3)\n'
    tests = "def test_ok() -> None:\n    assert True\n"
    assert not run_checks(script, tests).passed
    assert run_checks(
        script, tests, constraints=Constraints(smoke_args=["--x", "1"])
    ).passed


def test_timeout_kills_the_script():
    script = 'import time\n\nif __name__ == "__main__":\n    time.sleep(30)\n'
    tests = "def test_ok() -> None:\n    assert True\n"
    report = run_checks(script, tests, timeout=1)
    smoke = names(report)["smoke"]
    assert smoke.timed_out and not smoke.passed
    assert "timeout" in str(smoke)


def test_disallowed_import_is_flagged():
    script = 'import requests\nimport yaml\n\nif __name__ == "__main__":\n    pass\n'
    tests = "def test_ok() -> None:\n    assert True\n"
    report = run_checks(
        script,
        tests,
        run_script=False,
        constraints=Constraints(allowed_dependencies=["pyyaml"]),
    )
    imports = names(report)["imports"]
    assert not imports.passed
    assert "`requests`" in imports.output and "`yaml`" not in imports.output


def test_no_imports_check_without_a_dependency_constraint():
    assert "imports" not in names(run_checks(FIXED, TESTS))


def test_no_tests_collected_fails():
    report = run_checks(FIXED, "x = 1\n")
    pytest_check = names(report)["pytest"]
    assert not pytest_check.passed and "No tests were collected" in pytest_check.output


def test_locked_extra_test_files_run_too():
    locked = {
        "test_locked.py": "import script\n\n\ndef test_l() -> None:\n    assert script.add(1, 1) == 2\n"
    }
    assert run_checks(FIXED, "", extra_test_files=locked).passed
    assert not run_checks(BUGGY, "", extra_test_files=locked).passed


def test_lint_is_advisory_by_default():
    pytest.importorskip("ruff")
    script = FIXED.replace(
        '"""Add two numbers."""', '"""Add two numbers."""\nimport os'
    )
    report = run_checks(script, TESTS)
    ruff = names(report)["ruff"]
    # Reported (so it reaches the model) but not a failure.
    assert report.passed and ruff.passed and ruff.advisory
    assert "F401" in ruff.output and "advisory" in ruff.output
    assert "[ADVISORY] ruff" in str(report) and "F401" in str(report)
    assert "advisory findings" in str(report).splitlines()[0]
    assert report.score == 0


def test_strict_lint_fails_on_any_finding():
    pytest.importorskip("ruff")
    script = FIXED.replace(
        '"""Add two numbers."""', '"""Add two numbers."""\nimport os'
    )
    report = run_checks(script, TESTS, strict_lint=True)
    ruff = names(report)["ruff"]
    assert not report.passed and not ruff.passed and "F401" in ruff.output


def test_real_lint_errors_fail_even_when_advisory():
    pytest.importorskip("ruff")
    script = FIXED.replace("return a + b", "return a + b + undefined_name").replace(
        "print(add(2, 3))", "pass"
    )
    report = run_checks(
        script, "def test_x() -> None:\n    assert True\n", run_script=False
    )
    ruff = names(report)["ruff"]
    assert (
        not ruff.passed
        and "F821" in ruff.output
        and "these fail the run" in ruff.output
    )
    assert [c.name for c in report.failed] == ["ruff"]


def test_lint_off():
    assert names(run_checks(FIXED, TESTS, lint=False))["ruff"].skipped


# --- the smoke run ------------------------------------------------------------------

ARGPARSE_CLI = """import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    args = parser.parse_args(argv)
    print(args.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
CLI_TESTS = (
    "import tool\n\n\ndef test_main(capsys):\n    assert tool.main(['x']) == 0\n"
)


def test_argparse_cli_that_requires_args_is_smoke_run_with_help():
    report = run_checks(ARGPARSE_CLI, CLI_TESTS, script_name="tool.py")
    smoke = names(report)["smoke"]
    assert smoke.passed, str(report)
    assert "command: python tool.py --help" in smoke.output
    assert "exit code: 0" in smoke.output


def test_explicit_empty_smoke_args_forces_a_bare_run_and_explains_the_failure():
    report = run_checks(
        ARGPARSE_CLI,
        CLI_TESTS,
        script_name="tool.py",
        constraints=Constraints(smoke_args=()),
    )
    smoke = names(report)["smoke"]
    assert not smoke.passed and smoke.returncode == 2
    # The model is shown the command, the exit code and stderr.
    assert "command: python tool.py\n" in smoke.output
    assert "exit code: 2" in smoke.output
    assert (
        "--- stderr ---" in smoke.output
        and "the following arguments are required: file" in smoke.output
    )


def test_bare_script_without_argparse_that_needs_args_gets_a_clear_message():
    script = 'import sys\n\nif __name__ == "__main__":\n    print(open(sys.argv[1]).read())\n'
    tests = "def test_ok() -> None:\n    assert True\n"
    smoke = names(run_checks(script, tests))["smoke"]
    assert not smoke.passed
    assert "command: python script.py\n" in smoke.output
    assert "IndexError" in smoke.output
    assert "NO arguments" in smoke.output and "argparse" in smoke.output


def test_smoke_args_are_described_in_the_constraints_the_model_reads():
    default = str(Constraints())
    assert "python <script> --help" in default and "NO arguments" in default
    assert "python <script> --x 1`" in str(Constraints(smoke_args=["--x", "1"]))


def test_stdout_and_stderr_are_both_in_the_smoke_report():
    script = (
        "import sys\n\nif __name__ == '__main__':\n"
        "    print('to-stdout')\n    print('to-stderr', file=sys.stderr)\n    sys.exit(3)\n"
    )
    smoke = names(run_checks(script, "def test_ok() -> None:\n    assert True\n"))[
        "smoke"
    ]
    assert "--- stdout ---\nto-stdout" in smoke.output
    assert (
        "--- stderr ---\nto-stderr" in smoke.output and "exit code: 3" in smoke.output
    )


# --- imports under --stdlib-only ------------------------------------------------------


def test_stdlib_only_import_failure_names_module_file_and_line():
    script = '"""x."""\nimport os\nimport numpy as np\n\n\nif __name__ == "__main__":\n    pass\n'
    tests = "import word_freq\n\n\ndef test_ok() -> None:\n    assert True\n"
    report = run_checks(
        script,
        tests,
        constraints=Constraints(allowed_dependencies=[]),
        run_script=False,
    )
    imports = names(report)["imports"]
    assert not imports.passed
    assert (
        "script.py:3: `numpy` is not in the Python standard library" in imports.output
    )
    assert "test_script.py:1: `word_freq`" in imports.output
    assert "import script" in imports.output  # tells the tests how to import the script
    assert "standard library only" in imports.output
    assert "os" not in imports.output.replace(
        "not in", ""
    )  # stdlib modules are not named


def test_workdir_keeps_files(tmp_path):
    run_checks(FIXED, TESTS, workdir=tmp_path)
    assert (tmp_path / "script.py").read_text() == FIXED
    assert (tmp_path / "test_script.py").exists()


def test_secrets_are_scrubbed_from_the_child_environment():
    env = scrubbed_env(
        {
            "PATH": os.environ["PATH"],
            "OPENAI_API_KEY": "sk-x",
            "GH_TOKEN": "t",
            "MY_SECRET": "s",
            "HOME": "/h",
        }
    )
    assert set(env) >= {"PATH", "HOME"}
    assert not {"OPENAI_API_KEY", "GH_TOKEN", "MY_SECRET"} & set(env)
    script = (
        'import os\n\nif __name__ == "__main__":\n'
        '    if "FORGE_TEST_API_KEY" in os.environ:\n'
        "        raise SystemExit(1)\n"
    )
    tests = "def test_ok() -> None:\n    assert True\n"
    os.environ["FORGE_TEST_API_KEY"] = "sk-test"
    try:
        assert run_checks(script, tests).passed
    finally:
        del os.environ["FORGE_TEST_API_KEY"]
