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


def test_lint_runs_when_ruff_installed():
    pytest.importorskip("ruff")
    script = FIXED.replace(
        '"""Add two numbers."""', '"""Add two numbers."""\nimport os'
    )
    report = run_checks(script, TESTS)
    ruff = names(report)["ruff"]
    assert not ruff.passed and "F401" in ruff.output
    assert names(run_checks(script, TESTS, lint=False))["ruff"].skipped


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
        '    assert "FORGE_TEST_API_KEY" not in os.environ\n'
    )
    tests = "def test_ok() -> None:\n    assert True\n"
    os.environ["FORGE_TEST_API_KEY"] = "sk-test"
    try:
        assert run_checks(script, tests).passed
    finally:
        del os.environ["FORGE_TEST_API_KEY"]
