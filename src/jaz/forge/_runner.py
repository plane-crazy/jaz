"""Run a candidate script and its tests in a throwaway directory, and report what happened.

**This is process isolation, not a security sandbox.** The candidate runs as an ordinary
subprocess of your Python, as your user, on your machine, with your network and your
filesystem permissions. What the runner does give you:

- a fresh temporary working directory per run, deleted afterwards;
- a wall-clock timeout per subprocess, after which the whole process group is killed (POSIX);
- an environment with credential-looking variables (``*_API_KEY``, ``*TOKEN*``,
  ``*SECRET*``, ``*PASSWORD*``, ``*CREDENTIAL*``) removed, so a careless script does not
  print your provider key into the feedback the model reads;
- captured stdout/stderr, nothing inherited from your terminal.

It does not stop generated code from reading files elsewhere, opening sockets or deleting
things it can reach. Run model-written code you have not read inside a container or VM.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from ._types import CheckResult, Constraints, RunReport

if TYPE_CHECKING:
    from collections.abc import Iterator

_SECRET_ENV = re.compile(
    r"(API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE
)

# Distributions whose import name differs from the distribution name in more than case and
# `-`/`_`. Only consulted by the imports check; anything absent maps by normalisation.
_IMPORT_NAMES: dict[str, tuple[str, ...]] = {
    "pyyaml": ("yaml",),
    "beautifulsoup4": ("bs4",),
    "pillow": ("PIL",),
    "scikit-learn": ("sklearn",),
    "python-dateutil": ("dateutil",),
    "opencv-python": ("cv2",),
    "pyserial": ("serial",),
    "python-dotenv": ("dotenv",),
    "attrs": ("attr", "attrs"),
    "protobuf": ("google",),
}


def scrubbed_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """``base`` (default ``os.environ``) minus credential-looking variables."""
    env = {k: v for k, v in (base or os.environ).items() if not _SECRET_ENV.search(k)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONSTARTUP", None)
    return env


def _run(
    cmd: Sequence[str], *, cwd: Path, timeout: float, env: Mapping[str, str], name: str
) -> CheckResult:
    start = time.monotonic()
    posix = os.name == "posix"
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        # Its own session so a timeout can kill the script's children too.
        start_new_session=posix,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if posix:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:  # pragma: no cover - Windows
            proc.kill()
        out, _ = proc.communicate()
        return CheckResult(
            name=name,
            passed=False,
            output=(out or "") + f"\n[killed after {timeout:g}s timeout]",
            returncode=None,
            duration_s=time.monotonic() - start,
            timed_out=True,
        )
    return CheckResult(
        name=name,
        passed=proc.returncode == 0,
        output=out or "",
        returncode=proc.returncode,
        duration_s=time.monotonic() - start,
    )


def _tool_command(module: str, python: str) -> list[str] | None:
    """How to run a checker (``ruff``/``mypy``): on PATH, else as ``python -m``, else None."""
    exe = shutil.which(module)
    if exe:
        return [exe]
    if python == sys.executable and find_spec(module) is not None:
        return [python, "-m", module]
    return None


def _top_level_imports(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _allowed_import_names(dists: Sequence[str]) -> set[str]:
    allowed: set[str] = set()
    for dist in dists:
        key = dist.strip().lower()
        allowed.update(_IMPORT_NAMES.get(key, ()))
        allowed.add(re.split(r"[\s\[<>=!~;]", key, maxsplit=1)[0].replace("-", "_"))
    return allowed


def _imports_check(
    files: Mapping[str, str],
    allowed_dependencies: Sequence[str],
    local_modules: set[str],
) -> CheckResult:
    allowed = (
        _allowed_import_names(allowed_dependencies)
        | local_modules
        | {"pytest", "_pytest"}
    )
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    problems = []
    for fname, source in files.items():
        for mod in sorted(_top_level_imports(source)):
            if mod not in stdlib and mod.lower() not in allowed and mod not in allowed:
                problems.append(
                    f"{fname}: imports `{mod}`, which is not an allowed dependency"
                )
    if problems:
        allowed_text = ", ".join(allowed_dependencies) or "none (standard library only)"
        problems.append(f"Allowed third-party dependencies: {allowed_text}")
    return CheckResult(name="imports", passed=not problems, output="\n".join(problems))


@contextmanager
def _workdir(workdir: str | Path | None) -> Iterator[Path]:
    if workdir is not None:
        path = Path(workdir)
        path.mkdir(parents=True, exist_ok=True)
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="jaz-forge-") as tmp:
        yield Path(tmp)


def run_checks(
    script: str,
    tests: str,
    *,
    script_name: str = "script.py",
    tests_name: str | None = None,
    extra_test_files: Mapping[str, str] | None = None,
    constraints: Constraints | None = None,
    timeout: float = 60.0,
    run_script: bool = True,
    lint: bool = True,
    typecheck: bool = False,
    python: str | None = None,
    workdir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> RunReport:
    """Write the script and tests to a fresh directory and run every check on them.

    Checks, in order: ``syntax`` (both files compile), ``imports`` (only when
    ``constraints.allowed_dependencies`` is set), ``smoke`` (``python <script> *smoke_args``
    exits 0; disable with ``run_script=False``), ``pytest`` (every test file passes),
    ``ruff`` (``lint=True`` and ruff installed) and ``mypy`` (``typecheck=True`` and mypy
    installed). A checker that is not installed is reported as skipped, not failed. When the
    syntax check fails the rest are skipped, since they could only repeat it.

    Args:
        script: Source of the script.
        tests: Source of the pytest module; it is written as ``test_<script stem>.py`` and
            imports the script by its module name.
        script_name: File name of the script (its stem is the module name tests import).
        tests_name: File name for ``tests`` (default ``test_<script stem>.py``).
        extra_test_files: More test modules to run unchanged, ``{file name: source}`` — how
            :func:`jaz.forge.improve` keeps your original tests locked.
        constraints: Supplies ``smoke_args`` and ``allowed_dependencies``.
        timeout: Wall-clock seconds per subprocess.
        run_script: Whether to run the smoke check.
        lint: Whether to run ruff if it is installed.
        typecheck: Whether to run mypy if it is installed.
        python: The interpreter for the smoke run and pytest (default: this one). It needs
            pytest installed.
        workdir: Run in this directory and keep the files, instead of a temporary one.
        env: Base environment (default ``os.environ``); credential-looking variables are
            always removed.

    Returns:
        A :class:`RunReport`; ``report.passed`` is true iff nothing failed.

    This runs the candidate on your machine — see the module docstring: it is a
    subprocess with a timeout, not a sandbox.
    """
    constraints = constraints or Constraints()
    python = python or sys.executable
    stem = Path(script_name).stem
    tests_name = tests_name or f"test_{stem}.py"
    test_files = {tests_name: tests, **dict(extra_test_files or {})}
    report = RunReport()

    syntax_errors = []
    for fname, source in {script_name: script, **test_files}.items():
        try:
            compile(source, fname, "exec")
        except SyntaxError as exc:
            syntax_errors.append(
                f"{fname}:{exc.lineno}:{exc.offset}: {exc.msg}\n{exc.text or ''}"
            )
    report.checks.append(
        CheckResult(
            name="syntax", passed=not syntax_errors, output="\n".join(syntax_errors)
        )
    )
    later = ["smoke", "pytest", "ruff", "mypy"]
    if syntax_errors:
        report.checks.extend(
            CheckResult(
                name=n, passed=False, skipped=True, output="skipped: syntax error"
            )
            for n in later
        )
        return report

    if constraints.allowed_dependencies is not None:
        report.checks.append(
            _imports_check(
                {script_name: script, **test_files},
                constraints.allowed_dependencies,
                {stem, *(Path(f).stem for f in test_files)},
            )
        )

    run_env = scrubbed_env(env)
    with _workdir(workdir) as wd:
        (wd / script_name).write_text(script, encoding="utf-8")
        for fname, source in test_files.items():
            (wd / fname).write_text(source, encoding="utf-8")
        run_env["PYTHONPATH"] = str(wd)

        if run_script:
            report.checks.append(
                _run(
                    [python, script_name, *constraints.smoke_args],
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="smoke",
                )
            )
        else:
            report.checks.append(CheckResult(name="smoke", passed=True, skipped=True))

        pytest_result = _run(
            [
                python,
                "-m",
                "pytest",
                "-q",
                "--no-header",
                "-p",
                "no:cacheprovider",
                "-o",
                "addopts=",
                "--rootdir",
                str(wd),
                *test_files,
            ],
            cwd=wd,
            timeout=timeout,
            env=run_env,
            name="pytest",
        )
        if pytest_result.returncode == 5:
            pytest_result.output += (
                "\nNo tests were collected: write `def test_...()` functions."
            )
        report.checks.append(pytest_result)

        files = [script_name, *test_files]
        ruff = _tool_command("ruff", python) if lint else None
        if ruff:
            report.checks.append(
                _run(
                    [
                        *ruff,
                        "check",
                        "--isolated",
                        "--no-cache",
                        "--output-format",
                        "concise",
                        *files,
                    ],
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="ruff",
                )
            )
        else:
            why = "disabled" if not lint else "ruff is not installed"
            report.checks.append(
                CheckResult(name="ruff", passed=True, skipped=True, output=why)
            )

        mypy = _tool_command("mypy", python) if typecheck else None
        if mypy:
            report.checks.append(
                _run(
                    [
                        *mypy,
                        "--ignore-missing-imports",
                        "--no-error-summary",
                        "--cache-dir",
                        os.devnull,
                        script_name,
                    ],
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="mypy",
                )
            )
        else:
            why = "disabled" if not typecheck else "mypy is not installed"
            report.checks.append(
                CheckResult(name="mypy", passed=True, skipped=True, output=why)
            )
    return report
