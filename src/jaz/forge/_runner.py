"""Run a candidate script and its tests in a throwaway directory, and report what happened.

**With the default ``sandbox="none"`` this is process isolation, not a security sandbox.** The
candidate runs as an ordinary subprocess of your Python, as your user, on your machine, with
your network and your filesystem permissions. (``sandbox="docker"`` runs the two steps that
execute generated code, the smoke run and pytest, in a container instead: see
:mod:`jaz.forge._sandbox`.) What the runner does give you:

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
import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from . import _sandbox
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
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    env: Mapping[str, str],
    name: str,
    describe: str | None = None,
    cleanup: Callable[[], None] | None = None,
) -> CheckResult:
    """Run ``cmd``; with ``describe`` (the smoke run) keep stdout and stderr apart and report
    the command, its exit code and both streams, so the model can see exactly what happened.

    ``cleanup`` (sandboxed runs: ``docker rm -f <container>``) is called when the run times out
    or is interrupted, because killing the ``docker`` client does not stop the container."""
    start = time.monotonic()
    posix = os.name == "posix"
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if describe else subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        # Its own session so a timeout can kill the script's children too.
        start_new_session=posix,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException as exc:
        # Timed out, or interrupted (Ctrl+C): stop the container first, then the client.
        if cleanup is not None:
            cleanup()
        if not isinstance(exc, subprocess.TimeoutExpired):
            proc.kill()
            proc.communicate()
            raise
        if posix:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:  # pragma: no cover - Windows
            proc.kill()
        out, err = proc.communicate()
        timed_out = True
    out, err = out or "", err or ""
    if describe:
        status = (
            f"killed after {timeout:g}s timeout"
            if timed_out
            else (f"exit code: {proc.returncode}")
        )
        parts = [f"command: {describe}", status]
        if out.strip():
            parts += ["--- stdout ---", out.rstrip()]
        if err.strip():
            parts += ["--- stderr ---", err.rstrip()]
        if not out.strip() and not err.strip():
            parts.append("(no output)")
        out = "\n".join(parts)
    elif timed_out:
        out += f"\n[killed after {timeout:g}s timeout]"
    return CheckResult(
        name=name,
        passed=not timed_out and proc.returncode == 0,
        output=out,
        returncode=None if timed_out else proc.returncode,
        duration_s=time.monotonic() - start,
        timed_out=timed_out,
    )


# Ruff rules that mean the code is broken, not merely untidy: syntax errors (E9), invalid
# comparisons/assertions (F63), syntax-type pyflakes (F7) and undefined names (F82).
_LINT_ERRORS = "E9,F63,F7,F82"
# Security rules not enforced: try/except/pass and try/except/continue (S110, S112) are
# ordinary error handling in CLI tools, and importing (S404) or calling (S603) subprocess
# with a list of arguments is normal. S602 (shell=True), S605 (os.system) stay enforced.
_SECURITY_IGNORE = "S110,S112,S404,S603"
_SECURITY_ADVICE = (
    "\nFix every finding above in the script: see the secure-coding rules "
    "(no shell=True / os.system, no eval/exec/pickle/unsafe yaml, no hardcoded secrets, "
    "safe temp files and paths, strong hashes)."
)
#: A concrete fix for the ruff `S` rules a model most often trips over, shown next to the
#: finding so the repair is a one-line edit instead of a rewrite.
SECURITY_FIXES = {
    "S103": (
        "change the mask to 0o700 (or 0o744, 0o600, 0o644) or delete the `os.chmod` call: "
        "the check rejects any mask with group-execute or others-write bits (0o755, 0o750, "
        "0o775, 0o777 ...) and the spec does not need them. Edit only that line."
    ),
    "S108": "use `tempfile` (`tempfile.mkstemp` / `TemporaryDirectory`), not a fixed /tmp path.",
    "S105": "do not hardcode a password/token; read it from an argument or the environment.",
    "S106": "do not hardcode a password/token; read it from an argument or the environment.",
    "S113": "give the network call an explicit `timeout=`.",
    "S301": "do not use `pickle` on data you did not create; use json.",
    "S307": "do not use `eval`; parse the value (`ast.literal_eval`, `int`, `json.loads`).",
    "S324": "use `hashlib.sha256` (never md5/sha1) for hashing.",
    "S102": "do not use `exec`.",
    "S506": "use `yaml.safe_load`.",
    "S602": "pass a list of arguments to `subprocess.run([...])`; never `shell=True`.",
    "S605": "use `subprocess.run([...])` with a list of arguments, not `os.system`.",
    "S608": "use `?` placeholders in SQL, not string formatting.",
}
_SECURITY_CODE = re.compile(r"\b(S\d{3})\b")


def security_advice(output: str) -> str:
    """The advice appended to a failed `security` check: the generic rules plus, for each ruff
    `S` code in `output` that has one, the specific fix."""
    lines = []
    for code in dict.fromkeys(_SECURITY_CODE.findall(output)):
        fix = SECURITY_FIXES.get(code)
        if fix:
            lines.append(f"- {code}: {fix}")
    advice = _SECURITY_ADVICE
    if lines:
        advice += "\nHow to fix:\n" + "\n".join(lines)
    return advice


_ARG_LIBS = {"argparse", "optparse", "click", "typer", "fire", "docopt"}


def smoke_args_for(script: str, constraints: Constraints) -> list[str]:
    """The arguments of the smoke run.

    Explicit ``constraints.smoke_args`` win. Otherwise ``["--help"]`` if the script imports an
    argument-parsing library (a CLI that requires a FILE exits 2 when run bare, which says
    nothing about whether it works; ``--help`` exits 0 for any argparse program), and ``[]``
    (a bare run) if not.
    """
    if constraints.smoke_args is not None:
        return list(constraints.smoke_args)
    try:
        if _top_level_imports(script) & _ARG_LIBS:
            return ["--help"]
    except SyntaxError:
        pass
    return []


def _smoke_advice(
    constraints: Constraints, args: list[str], result: CheckResult
) -> str:
    if result.passed:
        return ""
    if constraints.smoke_args is not None:
        return "\nThe smoke arguments were fixed by the caller; make the script exit 0 for them."
    if not args:
        return (
            "\nThe smoke run passes NO arguments and the script did not exit 0. If it needs "
            "arguments, print usage and exit 0 when none are given, or use argparse (then the "
            "smoke run is `--help`). It must not wait for input."
        )
    return (
        "\nThe smoke run is `--help` (the script uses argparse). It must exit 0: keep "
        "argparse's default -h/--help working and build the parser before doing any work "
        "or reading any file."
    )


def _tool_command(module: str, python: str) -> list[str] | None:
    """How to run a checker (``ruff``/``mypy``): on PATH, else as ``python -m``, else None."""
    exe = shutil.which(module)
    if exe:
        return [exe]
    if python == sys.executable and find_spec(module) is not None:
        return [python, "-m", module]
    return None


def autofix_sources(
    sources: Mapping[str, str],
    *,
    python: str | None = None,
    timeout: float = 60.0,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Apply ruff's *safe* fixes (unused imports, unsorted imports, ...) to ``sources``.

    ``sources`` maps file names to source text. Returns ``{file name: fixed source}`` for the
    files that changed only; nothing else is touched. Never passes ``--unsafe-fixes``.

    Best effort: with ruff missing, failing, timing out, or producing a file that no longer
    compiles, the affected files are simply left alone (an empty result). Files that do not
    compile to begin with are not handed to ruff.
    """
    python = python or sys.executable
    ruff = _tool_command("ruff", python)
    if ruff is None:
        return {}
    todo: dict[str, str] = {}
    for fname, source in sources.items():
        if not source.strip():
            continue
        try:
            compile(source, fname, "exec")
        except (SyntaxError, ValueError):
            continue
        todo[fname] = source
    if not todo:
        return {}
    try:
        with _workdir(None) as wd:
            for fname, source in todo.items():
                (wd / fname).write_text(source, encoding="utf-8")
            result = _run(
                [
                    *ruff,
                    "check",
                    "--isolated",
                    "--no-cache",
                    "--fix",
                    "--exit-zero",
                    "--quiet",
                    # Sorting imports is not in ruff's default rule set; it is a safe fix.
                    "--extend-select",
                    "I",
                    *todo,
                ],
                cwd=wd,
                timeout=timeout,
                env=scrubbed_env(env),
                name="ruff-fix",
            )
            if not result.passed:  # ruff itself failed or timed out: skip the autofix
                return {}
            fixed: dict[str, str] = {}
            for fname, before in todo.items():
                after = (wd / fname).read_text(encoding="utf-8")
                if after == before:
                    continue
                try:
                    compile(after, fname, "exec")
                except (SyntaxError, ValueError):
                    continue
                fixed[fname] = after
            return fixed
    except (OSError, ValueError):  # no usable ruff, unreadable file: no autofix
        return {}


def _import_sites(source: str) -> list[tuple[str, int]]:
    """``(top-level module, line)`` for every import in ``source``."""
    sites: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            sites += [(a.name.split(".")[0], node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            sites.append((node.module.split(".")[0], node.lineno))
    return sites


def _top_level_imports(source: str) -> set[str]:
    return {mod for mod, _ in _import_sites(source)}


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
    script_module: str,
) -> CheckResult:
    allowed = (
        _allowed_import_names(allowed_dependencies)
        | local_modules
        | {"pytest", "_pytest"}
    )
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    problems = []
    for fname, source in files.items():
        seen: set[str] = set()
        for mod, line in sorted(_import_sites(source), key=lambda t: t[1]):
            if mod in stdlib or mod.lower() in allowed or mod in allowed or mod in seen:
                continue
            seen.add(mod)
            msg = f"{fname}:{line}: `{mod}` is not in the Python standard library and is not an allowed dependency"
            if fname.startswith("test_"):
                msg += (
                    f". If you meant the script under test, import it as "
                    f"`import {script_module}` (that is the only local module)"
                )
            problems.append(msg)
    if problems:
        if allowed_dependencies:
            rule = "Allowed third-party packages: " + ", ".join(allowed_dependencies)
        else:
            rule = "The constraint is standard library only (no third-party packages)"
        problems.append(
            f"{rule}. Remove each offending import and use the standard library instead "
            "(e.g. argparse, collections, re, json, pathlib, csv)."
        )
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
    strict_lint: bool = False,
    typecheck: bool = False,
    python: str | None = None,
    workdir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    on_check: Callable[[str], None] | None = None,
    sandbox: Literal["none", "docker"] = "none",
    sandbox_image: str | None = None,
    security_check: bool = True,
) -> RunReport:
    """Write the script and tests to a fresh directory and run every check on them.

    Checks, in order: ``syntax`` (both files compile), ``imports`` (only when
    ``constraints.allowed_dependencies`` is set), ``smoke`` (``python <script> --help`` if it
    uses argparse, else a bare ``python <script>``, or ``constraints.smoke_args`` when given;
    must exit 0; the report shows the command, exit code, stdout and stderr; disable with
    ``run_script=False``), ``pytest`` (every test file passes),
    ``ruff`` (``lint=True`` and ruff installed; advisory unless ``strict_lint``) and ``mypy`` (``typecheck=True`` and mypy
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
        lint: Whether to run ruff if it is installed. By default lint is *advisory*: its
            findings are in the report (and so reach the model) but only ruff's real-error
            rules (``E9,F63,F7,F82``: syntax errors, undefined names, ...) fail the check.
        strict_lint: Fail the check on any ruff finding.
        typecheck: Whether to run mypy if it is installed.
        python: The interpreter for the smoke run and pytest (default: this one). It needs
            pytest installed.
        workdir: Run in this directory and keep the files, instead of a temporary one.
        env: Base environment (default ``os.environ``); credential-looking variables are
            always removed.
        on_check: Called with each check's name (``syntax``, ``imports``, ``smoke``,
            ``pytest``, ``ruff``, ``mypy``) just before it runs; for progress display.
        sandbox: ``"none"`` (the default here, as before) runs the smoke run and pytest as
            ordinary subprocesses of this Python. ``"docker"`` runs just those two, which
            execute the generated code, in a hardened ``--network=none`` container (see
            :mod:`jaz.forge._sandbox`); ``syntax``, ``imports``, ``ruff`` and ``mypy`` only read
            the source and always run on the host. ``python`` does not apply to sandboxed runs
            (the container's own ``python`` is used). Raises
            :class:`jaz.forge.SandboxError` if Docker is missing or stopped.
        sandbox_image: The Docker image for ``sandbox="docker"`` (default
            ``jaz-forge-sandbox:py312``, built on first use). Needs ``python`` and ``pytest``.
        security_check: Run the ``security`` check on the script (ruff's ``S`` rules, bandit);
            on by default. It reads the source, so it runs on the host. See
            ``_SECURITY_IGNORE`` for the rules that are left out.

    Returns:
        A :class:`RunReport`; ``report.passed`` is true iff nothing failed.

    With ``sandbox="none"`` this runs the candidate on your machine — see the module
    docstring: a subprocess with a timeout, not a sandbox. With ``sandbox="docker"`` the
    smoke run and pytest run in a container instead.
    """
    if sandbox not in ("none", "docker"):
        raise ValueError(f"sandbox must be 'none' or 'docker', got {sandbox!r}")
    if sandbox == "docker":
        sandbox_image = _sandbox.ensure_docker_sandbox(
            sandbox_image
        )  # fail before running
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

    def announce(check: str) -> None:
        if on_check is not None:
            on_check(check)

    announce("syntax")
    later = ["smoke", "pytest", "ruff", "security", "mypy"]
    if syntax_errors:
        report.checks.extend(
            CheckResult(
                name=n, passed=False, skipped=True, output="skipped: syntax error"
            )
            for n in later
        )
        return report

    if constraints.allowed_dependencies is not None:
        announce("imports")
        report.checks.append(
            _imports_check(
                {script_name: script, **test_files},
                constraints.allowed_dependencies,
                {stem, *(Path(f).stem for f in test_files)},
                stem,
            )
        )

    run_env = scrubbed_env(env)
    with _workdir(workdir) as wd:
        (wd / script_name).write_text(script, encoding="utf-8")
        for fname, source in test_files.items():
            (wd / fname).write_text(source, encoding="utf-8")
        run_env["PYTHONPATH"] = str(wd)
        if sandbox == "docker":
            _sandbox.make_readable(wd)

        with contextlib.ExitStack() as boxes:
            box: _sandbox.SandboxContainer | None = None
            if sandbox == "docker":
                assert sandbox_image is not None
                # ONE container for this call: smoke and pytest both run inside it.
                box = boxes.enter_context(_sandbox.SandboxContainer(wd, sandbox_image))

            def launch(
                argv: list[str],
            ) -> tuple[list[str], Callable[[], None] | None]:
                """The command for a step that executes generated code, and its timeout hook."""
                if box is None:
                    return [python, *argv], None
                box.ensure_running()
                return box.exec_command(["python", *argv]), box.discard

            if run_script:
                announce("smoke")
            if run_script:
                args = smoke_args_for(script, constraints)
                cmd, cleanup = launch([script_name, *args])
                smoke = _run(
                    cmd,
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="smoke",
                    describe=" ".join(["python", script_name, *args]),
                    cleanup=cleanup,
                )
                if sandbox == "docker":
                    smoke.output += _sandbox.advice(smoke.returncode)
                smoke.output += _smoke_advice(constraints, args, smoke)
                report.checks.append(smoke)
            else:
                report.checks.append(
                    CheckResult(name="smoke", passed=True, skipped=True)
                )

            if box is not None and run_script and not box.reset_tmp():
                # Could not empty /tmp: start over with a fresh container instead.
                box.discard()

            announce("pytest")
            in_box = sandbox == "docker"
            cmd, cleanup = launch(
                [
                    "-m",
                    "pytest",
                    "-q",
                    "--no-header",
                    # Short tracebacks: the default ones can run to 20k+ characters, which
                    # overflows a small model's context before it reaches the failure.
                    "--tb=short",
                    "-p",
                    "no:cacheprovider",
                    "-o",
                    "addopts=",
                    "--rootdir",
                    _sandbox.WORKDIR if in_box else str(wd),
                    # The workspace is read-only in the sandbox: `tmp_path` lives in /tmp.
                    *([f"--basetemp={_sandbox.PYTEST_BASETEMP}"] if in_box else []),
                    *test_files,
                ]
            )
            pytest_result = _run(
                cmd,
                cwd=wd,
                timeout=timeout,
                env=run_env,
                name="pytest",
                cleanup=cleanup,
            )
            if in_box:
                pytest_result.output += _sandbox.advice(pytest_result.returncode)
            if pytest_result.returncode == 5:
                pytest_result.output += (
                    "\nNo tests were collected: the test file has no `test_*` functions (or "
                    "their names do not start with `test_`). Write `def test_...()` functions."
                )
            report.checks.append(pytest_result)

            files = [script_name, *test_files]
            ruff = _tool_command("ruff", python) if lint else None
            if ruff:
                announce("ruff")
            if ruff:
                base = [*ruff, "check", "--isolated", "--no-cache"]
                full = _run(
                    [*base, "--output-format", "concise", *files],
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="ruff",
                )
                if not strict_lint and full.returncode in (0, 1):
                    # Advisory: the findings stay in the report, but only real errors fail it.
                    errors = _run(
                        [
                            *base,
                            "--select",
                            _LINT_ERRORS,
                            "--output-format",
                            "concise",
                            *files,
                        ],
                        cwd=wd,
                        timeout=timeout,
                        env=run_env,
                        name="ruff",
                    )
                    findings = full.output.strip()
                    if errors.returncode == 1:
                        full.output = (
                            f"errors (these fail the run):\n{errors.output.strip()}\n\n"
                            f"all findings:\n{findings}"
                        )
                    else:
                        full.passed = True
                        full.advisory = full.returncode == 1
                        full.output = (
                            "advisory style findings (they do not fail the run; fix them if easy):\n"
                            + findings
                            if full.advisory
                            else ""
                        )
                report.checks.append(full)
            else:
                why = "disabled" if not lint else "ruff is not installed"
                report.checks.append(
                    CheckResult(name="ruff", passed=True, skipped=True, output=why)
                )

            # Security: ruff's bandit rules on the script only. Tests are excluded: `assert`
            # and fixture strings trip several rules. Reads the source, runs on the host.
            sec = _tool_command("ruff", python) if security_check else None
            if sec:
                announce("security")
                found = _run(
                    [
                        *sec,
                        "check",
                        "--isolated",
                        "--no-cache",
                        "--select",
                        "S",
                        "--ignore",
                        _SECURITY_IGNORE,
                        "--output-format",
                        "concise",
                        script_name,
                    ],
                    cwd=wd,
                    timeout=timeout,
                    env=run_env,
                    name="security",
                )
                if (
                    not found.passed
                    and found.returncode not in (1, None)
                    and not found.timed_out
                ):
                    found.output += (
                        "\n[security: ruff itself failed; the script was not checked]"
                    )
                elif not found.passed:
                    found.output = found.output.rstrip() + security_advice(found.output)
                report.checks.append(found)
            else:
                why = "disabled" if not security_check else "ruff is not installed"
                report.checks.append(
                    CheckResult(name="security", passed=True, skipped=True, output=why)
                )

            mypy = _tool_command("mypy", python) if typecheck else None
            if mypy:
                announce("mypy")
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
