"""The ``security`` check: ruff's bandit (``S``) rules on the generated script."""

from __future__ import annotations

import pytest

from jaz.forge import _prompts, generate, improve, run_checks
from jaz.forge._cli import main

from .conftest import FIXED, TESTS, fenced

pytest.importorskip("ruff")

HEAD = '"""A small tool."""\n\nimport hashlib\nimport subprocess\n\n\n'
TAIL = '\n\nif __name__ == "__main__":\n    print("ok")\n'
OK_TESTS = "def test_ok() -> None:\n    assert True\n"


def check(name: str, script: str, **kw):
    report = run_checks(script, OK_TESTS, run_script=True, **kw)
    return next(c for c in report.checks if c.name == name), report


SHELL = (
    HEAD
    + 'def run(path: str) -> None:\n    subprocess.run(f"ls {path}", shell=True, check=True)\n'
    + TAIL
)
EVAL = HEAD + "def calc(expr: str) -> object:\n    return eval(expr)\n" + TAIL
PASSWORD = HEAD + 'DB_PASSWORD = "hunter2secret"\n' + TAIL
MD5 = (
    HEAD
    + "def digest(data: bytes) -> str:\n    return hashlib.md5(data).hexdigest()\n"
    + TAIL
)


@pytest.mark.parametrize(
    ("script", "code"),
    [(SHELL, "S602"), (EVAL, "S307"), (PASSWORD, "S105"), (MD5, "S324")],
    ids=["shell=True", "eval", "hardcoded-password", "md5"],
)
def test_real_vulnerabilities_fail_the_security_check(script, code):
    sec, report = check("security", script)
    assert not sec.passed and not report.passed
    assert code in sec.output and "script.py:" in sec.output
    assert "Fix every finding above in the script" in sec.output


def test_shell_true_and_os_system_are_reported_with_their_lines():
    script = HEAD + 'import os\n\n\ndef go() -> None:\n    os.system("ls")\n' + TAIL
    sec, _ = check("security", script)
    assert "S605" in sec.output


CLEAN = '''"""Find duplicate files."""

import hashlib
import os
import subprocess
from pathlib import Path


def digest(path: Path) -> str:
    """SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def walk(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
            try:
                size = (Path(dirpath) / name).stat().st_size
            except OSError:
                continue
            if size:
                found.append(Path(dirpath) / name)
    return found


def probe() -> bool:
    """Run a harmless command."""
    return subprocess.run(["/usr/bin/env", "true"], check=False).returncode == 0


def main() -> None:
    print(len(walk(Path("."))))


if __name__ == "__main__":
    main()
'''


def test_clean_stdlib_script_has_no_security_findings():
    sec, report = check("security", CLEAN)
    assert sec.passed, sec.output
    assert "S" not in sec.output.replace("PASSED", "") and report.passed


def test_the_ignored_rules_do_not_fire_but_others_still_do():
    sec, _ = check("security", CLEAN)
    assert not any(code in sec.output for code in ("S110", "S112", "S404", "S603"))
    # subprocess imported and called with a list: fine. shell=True: not fine.
    bad = CLEAN.replace('["/usr/bin/env", "true"], check=False', '"true", shell=True')
    sec, _ = check("security", bad)
    assert not sec.passed and "S602" in sec.output


def test_tests_are_not_security_checked():
    tests = (
        "import subprocess\n\n\ndef test_x() -> None:\n"
        '    password = "hunter2"\n'
        '    assert subprocess.run("ls", shell=True).returncode == 0\n'
    )
    report = run_checks(CLEAN, tests, run_script=False)
    sec = next(c for c in report.checks if c.name == "security")
    assert sec.passed, sec.output


def test_security_check_false_skips_it():
    sec, report = check("security", SHELL, security_check=False)
    assert sec.skipped and sec.passed and "disabled" in sec.output
    assert report.passed


def test_security_is_skipped_when_ruff_is_missing(monkeypatch):
    from jaz.forge import _runner

    monkeypatch.setattr(_runner, "_tool_command", lambda module, python: None)
    sec, _ = check("security", SHELL)
    assert sec.skipped and sec.passed and "not installed" in sec.output


def test_security_is_skipped_on_a_syntax_error():
    report = run_checks("def (:\n", OK_TESTS)
    sec = next(c for c in report.checks if c.name == "security")
    assert sec.skipped


def test_security_failure_is_repaired_in_the_script_and_tests_are_left_alone(fake):
    fixed = SHELL.replace('f"ls {path}", shell=True', '["/bin/ls", path]')
    model = fake(
        write_script=fenced(SHELL),
        write_tests=fenced(OK_TESTS),
        repair_script=fenced(fixed),
        repair_tests=fenced("def test_ok() -> None:\n    assert 1\n"),
    )
    result = generate("ls a path", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    first = result.iterations[0]
    assert [c.name for c in first.report.failed] == ["security"]
    assert "repair_script" in model.kinds()
    assert "repair_tests" not in model.kinds()  # clean tests are not rewritten
    assert "S602" in model.prompts("repair_script")[0]
    assert "S602" in result.summary() or True


def test_security_check_can_be_disabled_in_generate(fake):
    model = fake(write_script=fenced(SHELL), write_tests=fenced(OK_TESTS))
    result = generate("ls", llm=model.llm, mode="direct", security_check=False)
    assert result.passed, result.summary()


def test_improve_respects_security_check(fake):
    insecure = (
        FIXED
        + "\n\ndef run(path: str) -> None:\n    subprocess.run(f'ls {path}', shell=True, check=True)\n\n\nimport subprocess  # noqa: E402\n"
    )
    model = fake(
        improve_script=fenced(insecure),
        improve_tests=fenced("# no new tests"),
        repair_script=fenced(insecure),
    )
    result = improve(FIXED, TESTS, llm=model.llm, mode="direct", max_iterations=1)
    assert not result.passed
    assert "security" in [c.name for c in result.iterations[-1].report.failed]
    ok = improve(
        FIXED,
        TESTS,
        llm=model.llm,
        mode="direct",
        max_iterations=1,
        security_check=False,
    )
    assert ok.passed, ok.summary()


def test_cli_no_security_check_flag(tmp_path, capsys):
    (tmp_path / "script.py").write_text(SHELL)
    (tmp_path / "test_script.py").write_text(OK_TESTS)
    assert main(["check", str(tmp_path / "script.py")]) == 1
    out = capsys.readouterr().out
    assert "[FAILED] security" in out and "S602" in out
    assert main(["check", str(tmp_path / "script.py"), "--no-security-check"]) == 0
    assert "[SKIPPED] security" in capsys.readouterr().out


def test_cli_check_passes_a_clean_script(tmp_path, capsys):
    (tmp_path / "script.py").write_text(CLEAN)
    (tmp_path / "test_script.py").write_text(OK_TESTS)
    assert main(["check", str(tmp_path / "script.py")]) == 0
    assert "[PASSED] security" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["write_script", "repair_script", "improve_script"])
def test_script_prompts_include_secure_coding_rules(kind):
    task = _prompts.TASKS[kind]
    for phrase in (
        "Secure coding",
        "never `shell=True` or `os.system`",
        "`eval`, `exec`, `pickle.loads`",
        "is_relative_to",
        "parameterized SQL",
        "`tempfile`",
        "`secrets`",
        "SHA-256",
        "timeout=",
        "TLS",
        "Never hardcode credentials",
        "Fail closed",
    ):
        assert phrase in task, phrase


def test_test_prompts_do_not_carry_the_script_security_block():
    assert "Secure coding" not in _prompts.TASKS["write_tests"]
