"""The Docker sandbox: command construction, timeouts, preflight, auto-build, CLI flags.

No Docker daemon is needed: ``docker`` is either replaced (``_sandbox._docker``) or a small
fake executable on ``PATH`` that logs its arguments.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import stat
import subprocess
from pathlib import Path

import pytest

from jaz.forge import (
    ForgeResult,
    SandboxError,
    _cli,
    _runner,
    _sandbox,
    ensure_docker_sandbox,
    generate,
    improve,
    run_checks,
)
from jaz.forge._cli import main
from jaz.forge._types import CheckResult
from jaz.llm import MockLLM

from .conftest import FIXED, TESTS, fenced

posix_only = pytest.mark.skipif(os.name != "posix", reason="uses a fake docker script")


def cp(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class FakeDocker:
    """Stands in for ``_sandbox._docker``; ``script`` maps a subcommand to its result."""

    def __init__(self, **script: subprocess.CompletedProcess) -> None:
        self.script = script
        self.calls: list[tuple[tuple[str, ...], str | None]] = []

    def __call__(self, *args: str, timeout: float, stdin_text: str | None = None):
        self.calls.append((args, stdin_text))
        key = " ".join(args[:2]) if args[0] == "image" else args[0]
        return self.script.get(key, cp())

    def verbs(self) -> list[str]:
        return [" ".join(a[:2]) if a[0] == "image" else a[0] for a, _ in self.calls]


@pytest.fixture
def docker(monkeypatch):
    """A working fake docker on PATH (the image exists)."""
    fake = FakeDocker()
    monkeypatch.setattr(_sandbox, "_docker", fake)
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    return fake


@pytest.fixture
def docker_default(monkeypatch):
    """The real CLI default: sandboxing on."""
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "docker")


# --- the docker run command -------------------------------------------------------------


def test_docker_run_command_is_hardened(tmp_path):
    cmd = _sandbox.docker_run_command(
        ["python", "script.py", "--help"],
        workdir=tmp_path,
        image="img:1",
        name="jaz-forge-abc",
        selinux=False,
    )
    assert cmd[:3] == ["docker", "run", "--rm"]
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--memory=1g",
        "--cpus=2",
    ):
        assert flag in cmd
    assert cmd[cmd.index("--name") + 1] == "jaz-forge-abc"
    assert cmd[cmd.index("--tmpfs") + 1] == "/tmp:rw,nosuid,size=256m"
    assert cmd[cmd.index("--user") + 1] == "65534:65534"
    assert cmd[cmd.index("-w") + 1] == "/work"
    assert cmd[cmd.index("-v") + 1] == f"{tmp_path.resolve()}:/work:ro"
    envs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"]
    assert {"PYTHONDONTWRITEBYTECODE=1", "HOME=/tmp", "TMPDIR=/tmp"} <= set(envs)
    assert "PYTHONPATH=/work" in envs
    # the image comes right before the command that runs inside
    assert cmd[-4:] == ["img:1", "python", "script.py", "--help"]


def test_no_host_environment_is_passed_into_the_container(tmp_path):
    cmd = _sandbox.docker_run_command(["python"], workdir=tmp_path, image="i", name="n")
    assert "--env-file" not in cmd and "-e" in cmd
    assert all(
        "=" in cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"
    )  # fixed values only


def test_selinux_hosts_get_the_z_mount_option(tmp_path):
    on = _sandbox.docker_run_command(
        ["x"], workdir=tmp_path, image="i", name="n", selinux=True
    )
    off = _sandbox.docker_run_command(
        ["x"], workdir=tmp_path, image="i", name="n", selinux=False
    )
    assert on[on.index("-v") + 1].endswith(":/work:ro,z")
    assert off[off.index("-v") + 1].endswith(":/work:ro")


def test_container_names_are_unique():
    assert _sandbox.container_name() != _sandbox.container_name()
    assert _sandbox.container_name().startswith("jaz-forge-")


@posix_only
def test_workspace_is_made_readable_for_the_unprivileged_user(tmp_path):
    d = tmp_path / "w"
    d.mkdir(mode=0o700)
    (d / "script.py").write_text("x = 1\n")
    (d / "script.py").chmod(0o600)
    _sandbox.make_readable(d)
    assert stat.S_IMODE(d.stat().st_mode) == 0o755
    assert stat.S_IMODE((d / "script.py").stat().st_mode) == 0o644


def test_exit_codes_that_mean_the_container_failed_get_advice():
    assert "137" in _sandbox.advice(137) and "memory" in _sandbox.advice(137)
    assert "docker itself failed" in _sandbox.advice(125)
    assert (
        _sandbox.advice(0) == ""
        and _sandbox.advice(1) == ""
        and _sandbox.advice(None) == ""
    )


# --- which steps run in the container ---------------------------------------------------


@pytest.fixture
def spied_runs(monkeypatch, docker):
    """Record every command ``run_checks`` runs, answering success without running anything."""
    seen: list[tuple[str, list[str]]] = []

    def fake_run(cmd, *, name, **kwargs):
        seen.append((name, list(cmd)))
        return CheckResult(name=name, passed=True, returncode=0, output="")

    monkeypatch.setattr(_runner, "_run", fake_run)
    return seen


def test_only_smoke_and_pytest_run_in_the_container(spied_runs):
    report = run_checks(FIXED, TESTS, sandbox="docker", typecheck=True)
    assert report.passed
    by_name = {name: cmd for name, cmd in spied_runs}
    assert by_name["smoke"][:2] == ["docker", "exec"]
    assert by_name["pytest"][:2] == ["docker", "exec"]
    # the static checks only read the source and stay on the host
    for static in ("ruff", "mypy"):
        if static in by_name:
            assert "docker" not in by_name[static][0]
            assert "run" not in by_name[static][:2]


def test_sandboxed_pytest_uses_a_container_tmp_basetemp_and_readonly_root(spied_runs):
    run_checks(FIXED, TESTS, sandbox="docker", sandbox_image="img:2")
    cmd = dict(spied_runs)["pytest"]
    inner = cmd[cmd.index("-w", 3) + 2 :] if cmd[3] == "-w" else cmd[3:]
    inner = cmd[5:]  # docker exec -w /work <name> ...
    assert inner[:3] == ["python", "-m", "pytest"]
    assert "--basetemp=/tmp/pytest-tmp" in inner
    assert inner[inner.index("--rootdir") + 1] == "/work"
    assert "no:cacheprovider" in inner
    assert inner[-1] == "test_script.py"
    smoke = dict(spied_runs)["smoke"]
    assert smoke[5:] == ["python", "script.py"]
    assert smoke[4] == cmd[4]  # the same container


def test_unsandboxed_run_does_not_touch_docker(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("docker must not be used")

    monkeypatch.setattr(_sandbox, "_docker", boom)
    monkeypatch.setattr(_sandbox, "_docker_exe", boom)
    assert run_checks(FIXED, TESTS).passed  # default: sandbox="none"
    assert run_checks(FIXED, TESTS, sandbox="none").passed


def test_unknown_sandbox_value_is_rejected():
    with pytest.raises(ValueError, match="sandbox must be"):
        run_checks(FIXED, TESTS, sandbox="vm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sandbox must be"):
        generate("x", sandbox="vm")  # type: ignore[arg-type]


def test_the_library_default_stays_unsandboxed():
    for fn in (run_checks, generate, improve):
        assert inspect.signature(fn).parameters["sandbox"].default == "none"


# --- timeouts ---------------------------------------------------------------------------


def fake_docker_on_path(
    tmp_path, monkeypatch, *, run_body="sleep 30", info_rc=0, inspect_rc=0
):
    log = tmp_path / "docker.log"
    exe = tmp_path / "bin" / "docker"
    exe.parent.mkdir()
    exe.write_text(
        "#!/bin/sh\n"
        f'echo "$@" | tr "\\n" " " >> "{log}"; echo >> "{log}"\n'
        'case "$1" in\n'
        f"  info) exit {info_rc};;\n"
        f"  image) exit {inspect_rc};;\n"
        '  run) case "$*" in *--detach*) echo cid; exit 0;; esac ;;\n'
        f'  exec) case "$*" in *listdir*) exit 0;; esac; {run_body};;\n'
        "esac\n"
        "exit 0\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    return log


@posix_only
def test_timeout_removes_the_container_by_name(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch)
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=1, lint=False)
    smoke = next(c for c in report.checks if c.name == "smoke")
    assert smoke.timed_out and not smoke.passed
    lines = log.read_text().splitlines()
    runs = [ln for ln in lines if ln.startswith("run ")]
    removed = [ln.split()[-1] for ln in lines if ln.startswith("rm -f ")]
    names = [ln.split("--name ")[1].split()[0] for ln in runs]
    assert names and set(names) == set(removed)  # every started container was removed
    assert all(n.startswith("jaz-forge-") for n in names)


@posix_only
def test_a_finished_container_is_not_force_removed(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert all(c.passed for c in report.checks if c.name in ("smoke", "pytest"))
    lines = log.read_text().splitlines()
    assert len([ln for ln in lines if ln.startswith("run ")]) == 1  # one container
    assert (
        len([ln for ln in lines if ln.startswith("rm -f ")]) == 1
    )  # removed once, at the end


def test_run_calls_cleanup_on_timeout_and_on_interrupt(tmp_path):
    cleaned: list[str] = []
    result = _runner._run(
        ["python3", "-c", "import time; time.sleep(30)"],
        cwd=tmp_path,
        timeout=0.5,
        env=os.environ,
        name="x",
        cleanup=lambda: cleaned.append("t"),
    )
    assert result.timed_out and cleaned == ["t"]


# --- preflight --------------------------------------------------------------------------


def test_preflight_without_the_docker_cli(monkeypatch):
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: None)
    with pytest.raises(SandboxError, match=r"not found on PATH.*--nosandbox"):
        ensure_docker_sandbox()


def test_preflight_with_a_stopped_daemon(monkeypatch):
    fake = FakeDocker(
        info=cp(1, stderr="Cannot connect to the Docker daemon at npipe\n")
    )
    monkeypatch.setattr(_sandbox, "_docker", fake)
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    with pytest.raises(SandboxError) as exc:
        ensure_docker_sandbox()
    msg = str(exc.value)
    assert "Cannot connect to the Docker daemon" in msg
    assert "Docker Desktop" in msg and "--nosandbox" in msg
    assert fake.verbs() == ["info"]  # stopped at the first failure


def test_preflight_passes_and_is_remembered(docker):
    assert ensure_docker_sandbox() == "jaz-forge-sandbox:py312"
    assert docker.verbs() == ["info", "image inspect"]
    ensure_docker_sandbox()
    assert docker.verbs() == ["info", "image inspect"]  # not repeated


def test_missing_default_image_is_built_once_from_an_inline_dockerfile(monkeypatch):
    fake = FakeDocker(**{"image inspect": cp(1, stderr="No such image")})
    monkeypatch.setattr(_sandbox, "_docker", fake)
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    said: list[str] = []
    assert ensure_docker_sandbox(status=said.append) == "jaz-forge-sandbox:py312"
    assert fake.verbs() == ["info", "image inspect", "build"]
    args, dockerfile = fake.calls[-1]
    assert args == ("build", "-t", "jaz-forge-sandbox:py312", "-")
    assert dockerfile is not None
    assert (
        "FROM python:3.12-slim" in dockerfile
        and "pip install --no-cache-dir pytest" in dockerfile
    )
    assert len(said) == 1 and "building image jaz-forge-sandbox:py312" in said[0]
    assert "first run" in said[0]


def test_a_failed_build_is_a_clear_error(monkeypatch):
    fake = FakeDocker(
        **{
            "image inspect": cp(1),
            "build": cp(1, stderr="pull access denied\nERROR: no network"),
        }
    )
    monkeypatch.setattr(_sandbox, "_docker", fake)
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    with pytest.raises(
        SandboxError, match=r"building the sandbox image.*no network.*--nosandbox"
    ):
        ensure_docker_sandbox(status=lambda m: None)


def test_a_missing_custom_image_is_not_built(monkeypatch):
    fake = FakeDocker(**{"image inspect": cp(1)})
    monkeypatch.setattr(_sandbox, "_docker", fake)
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    with pytest.raises(SandboxError, match=r"'my/img:1' was not found"):
        ensure_docker_sandbox("my/img:1")
    assert "build" not in fake.verbs()


def test_custom_image_that_exists_is_used_as_is(docker):
    assert ensure_docker_sandbox("my/img:1") == "my/img:1"
    assert docker.calls[-1][0] == ("image", "inspect", "my/img:1")


def counting_llm():
    calls: list[object] = []

    def reply(messages):
        calls.append(messages)
        return fenced(FIXED)

    return MockLLM(reply), calls


@pytest.mark.parametrize("fn", ["generate", "improve"])
def test_a_missing_docker_fails_before_any_llm_call(monkeypatch, fn):
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: None)
    llm, calls = counting_llm()
    with pytest.raises(SandboxError, match="--nosandbox"):
        if fn == "generate":
            generate("add", llm=llm, mode="direct", sandbox="docker")
        else:
            improve(FIXED, TESTS, llm=llm, mode="direct", sandbox="docker")
    assert calls == []


def test_a_stopped_daemon_fails_before_any_llm_call(monkeypatch):
    monkeypatch.setattr(
        _sandbox, "_docker", FakeDocker(info=cp(1, stderr="daemon down"))
    )
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: "/usr/bin/docker")
    llm, calls = counting_llm()
    with pytest.raises(SandboxError, match="daemon down"):
        generate("add", llm=llm, mode="direct", sandbox="docker")
    assert calls == []


def test_cli_default_fails_cleanly_and_makes_no_llm_calls(
    monkeypatch, docker_default, tmp_path, capsys
):
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: None)
    llm, calls = counting_llm()
    with pytest.raises(
        SystemExit, match=r"jaz-forge: Docker was not found.*--nosandbox"
    ):
        main(
            ["generate", "add", "-o", str(tmp_path / "script.py"), "--mode", "direct"],
            llm=llm,
        )
    assert calls == []
    assert not (tmp_path / "script.py").exists()


def test_cli_check_preflights_before_running_checks(
    monkeypatch, docker_default, tmp_path
):
    monkeypatch.setattr(_sandbox, "_docker_exe", lambda: None)
    (tmp_path / "script.py").write_text(FIXED)
    (tmp_path / "test_script.py").write_text(TESTS)
    ran: list[int] = []
    monkeypatch.setattr(_cli, "run_checks", lambda *a, **k: ran.append(1))
    with pytest.raises(SystemExit, match="--nosandbox"):
        main(["check", str(tmp_path / "script.py")])
    assert ran == []


# --- CLI flags --------------------------------------------------------------------------


@pytest.fixture
def cli_spy(monkeypatch):
    """Stub the preflight and the run; record what the CLI passed on."""
    seen: dict[str, object] = {"preflight": []}

    def fake_ensure(image=None, *, status=None):
        seen["preflight"].append(image)  # type: ignore[union-attr]
        return image or "jaz-forge-sandbox:py312"

    def fake_generate(spec, **kwargs):
        seen["kwargs"] = kwargs
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "ensure_docker_sandbox", fake_ensure)
    monkeypatch.setattr(_cli, "generate", fake_generate)
    return seen


def run_generate(tmp_path, *extra):
    return main(
        [
            "generate",
            "add",
            "-o",
            str(tmp_path / "script.py"),
            "--mode",
            "direct",
            *extra,
        ],
        llm=object(),  # type: ignore[arg-type]
    )


UNSANDBOXED_WARNING = (
    "note: generated code runs on this machine in a subprocess with a timeout; "
    "this is not a security sandbox."
)


def test_cli_defaults_to_the_docker_sandbox(cli_spy, docker_default, tmp_path, capsys):
    run_generate(tmp_path)
    err = capsys.readouterr().err
    assert cli_spy["kwargs"]["sandbox"] == "docker"
    assert cli_spy["kwargs"]["sandbox_image"] == "jaz-forge-sandbox:py312"
    assert cli_spy["preflight"] == [None]
    assert "sandbox: docker (jaz-forge-sandbox:py312, network=none)" in err
    assert UNSANDBOXED_WARNING not in err


@pytest.mark.parametrize("flag", ["--nosandbox", "--no-sandbox"])
def test_cli_nosandbox_flags_disable_it_and_keep_the_warning(
    cli_spy, docker_default, tmp_path, capsys, flag
):
    run_generate(tmp_path, flag)
    err = capsys.readouterr().err
    assert cli_spy["kwargs"]["sandbox"] == "none"
    assert cli_spy["preflight"] == []  # Docker is never consulted
    assert UNSANDBOXED_WARNING in err
    assert "sandbox: docker" not in err


def test_cli_sandbox_image_is_passed_through(cli_spy, docker_default, tmp_path, capsys):
    run_generate(tmp_path, "--sandbox-image", "me/py:3.13")
    assert cli_spy["preflight"] == ["me/py:3.13"]
    assert cli_spy["kwargs"]["sandbox_image"] == "me/py:3.13"
    assert "sandbox: docker (me/py:3.13, network=none)" in capsys.readouterr().err


def test_cli_flags_exist_on_improve_and_check(
    monkeypatch, docker_default, tmp_path, capsys
):
    (tmp_path / "script.py").write_text(FIXED)
    (tmp_path / "test_script.py").write_text(TESTS)
    monkeypatch.setattr(
        _cli, "ensure_docker_sandbox", lambda image=None, status=None: image or "dflt"
    )
    got: dict[str, dict] = {}

    def fake_improve(script, tests=None, **kwargs):
        got["improve"] = kwargs
        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    def fake_checks(*args, **kwargs):
        got["check"] = kwargs
        from jaz.forge import RunReport

        return RunReport()

    monkeypatch.setattr(_cli, "improve", fake_improve)
    monkeypatch.setattr(_cli, "run_checks", fake_checks)
    base = str(tmp_path / "script.py")
    main(["improve", base, "--mode", "direct", "--sandbox-image", "x/y"], llm=object())  # type: ignore[arg-type]
    assert (got["improve"]["sandbox"], got["improve"]["sandbox_image"]) == (
        "docker",
        "x/y",
    )
    main(["improve", base, "--mode", "direct", "--no-sandbox"], llm=object())  # type: ignore[arg-type]
    assert got["improve"]["sandbox"] == "none"
    main(["check", base])
    assert (got["check"]["sandbox"], got["check"]["sandbox_image"]) == (
        "docker",
        "dflt",
    )
    main(["check", base, "--nosandbox"])
    assert got["check"]["sandbox"] == "none"
    err = capsys.readouterr().err
    assert err.count(UNSANDBOXED_WARNING) == 2


def test_parser_defaults_follow_default_sandbox(monkeypatch):
    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "docker")
    assert _cli.build_parser().parse_args(["check", "s.py"]).sandbox == "docker"
    assert (
        _cli.build_parser().parse_args(["check", "s.py", "--nosandbox"]).sandbox
        == "none"
    )


def test_the_shipped_cli_default_is_docker():
    import importlib

    # The autouse fixture patches the attribute; the source default is what ships.
    source = Path(importlib.import_module("jaz.forge._cli").__file__).read_text()  # type: ignore[arg-type]
    assert 'DEFAULT_SANDBOX = "docker"' in source


# --- one container per run_checks call ---------------------------------------------------


def _log_lines(log: Path, prefix: str) -> list[str]:
    return [ln for ln in log.read_text().splitlines() if ln.startswith(prefix)]


def _names_started(log: Path) -> list[str]:
    return [ln.split("--name ")[1].split()[0] for ln in _log_lines(log, "run ")]


def _names_removed(log: Path) -> list[str]:
    return [ln.split()[-1] for ln in _log_lines(log, "rm -f ")]


HARDENING = (
    "--network=none",
    "--read-only",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--pids-limit=256",
    "--memory=1g",
    "--cpus=2",
)


def test_detached_container_keeps_every_hardening_flag(tmp_path):
    box = _sandbox.SandboxContainer(tmp_path, "img:1", selinux=False)
    box.name = "jaz-forge-abc"
    cmd = box.start_command()
    assert cmd[:3] == ["docker", "run", "--detach"]
    for flag in HARDENING:
        assert flag in cmd
    assert cmd[cmd.index("--tmpfs") + 1] == "/tmp:rw,nosuid,size=256m"
    assert cmd[cmd.index("--user") + 1] == "65534:65534"
    assert cmd[cmd.index("-v") + 1] == f"{tmp_path.resolve()}:/work:ro"
    assert cmd[cmd.index("-w") + 1] == "/work"
    envs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"]
    assert {
        "PYTHONDONTWRITEBYTECODE=1",
        "HOME=/tmp",
        "TMPDIR=/tmp",
        "PYTHONPATH=/work",
    } <= set(envs)
    assert cmd[-4:-1] == ["img:1", "python", "-c"]
    z = _sandbox.SandboxContainer(tmp_path, "img:1", selinux=True)
    assert z.start_command()[z.start_command().index("-v") + 1].endswith(":/work:ro,z")


def test_exec_command_targets_the_container(tmp_path):
    box = _sandbox.SandboxContainer(tmp_path, "img", selinux=False)
    box.name = "jaz-forge-xyz"
    assert box.exec_command(["python", "script.py"]) == [
        "docker",
        "exec",
        "-w",
        "/work",
        "jaz-forge-xyz",
        "python",
        "script.py",
    ]


@posix_only
def test_smoke_and_pytest_share_one_container(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert all(c.passed for c in report.checks if c.name in ("smoke", "pytest"))
    started = _names_started(log)
    assert len(started) == 1 and "--detach" in _log_lines(log, "run ")[0]
    execs = _log_lines(log, "exec ")
    checks = [ln for ln in execs if "listdir" not in ln]
    assert len(checks) == 2
    assert all(started[0] in ln for ln in checks)  # both inside the one container
    assert "script.py" in checks[0] and "pytest" in checks[1]
    assert _names_removed(log) == started  # removed exactly once


@posix_only
def test_tmp_is_cleared_between_smoke_and_pytest(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    execs = _log_lines(log, "exec ")
    kinds = [
        "clear" if "listdir" in ln else ("pytest" if "pytest" in ln else "smoke")
        for ln in execs
    ]
    assert kinds == ["smoke", "clear", "pytest"]
    assert "listdir('/tmp')" in execs[1] or 'listdir("/tmp")' in execs[1]


@posix_only
def test_container_is_removed_when_a_check_fails(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo boom >&2; exit 1")
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert not report.passed
    assert _names_removed(log) == _names_started(log) and len(_names_started(log)) == 1


@posix_only
def test_smoke_timeout_replaces_the_container_before_pytest(tmp_path, monkeypatch):
    # smoke hangs; pytest (and the /tmp clearing) finish at once.
    log = fake_docker_on_path(
        tmp_path,
        monkeypatch,
        run_body='case "$*" in *pytest*) echo ok; exit 0;; *) sleep 30;; esac',
    )
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=1, lint=False)
    by = {c.name: c for c in report.checks}
    assert by["smoke"].timed_out and not by["smoke"].passed
    assert by["pytest"].passed and not by["pytest"].timed_out
    started = _names_started(log)
    assert (
        len(started) == 2 and started[0] != started[1]
    )  # hung one thrown away, fresh one
    assert sorted(_names_removed(log)) == sorted(started)  # neither is left behind
    pytest_exec = next(ln for ln in _log_lines(log, "exec ") if "pytest" in ln)
    assert started[1] in pytest_exec and started[0] not in pytest_exec


@posix_only
def test_pytest_timeout_removes_the_container(tmp_path, monkeypatch):
    log = fake_docker_on_path(
        tmp_path,
        monkeypatch,
        run_body='case "$*" in *pytest*) sleep 30;; *) echo ok; exit 0;; esac',
    )
    report = run_checks(FIXED, TESTS, sandbox="docker", timeout=1, lint=False)
    by = {c.name: c for c in report.checks}
    assert by["smoke"].passed and by["pytest"].timed_out
    assert sorted(_names_removed(log)) == sorted(_names_started(log))
    assert len(_names_started(log)) == 1


@posix_only
def test_keyboard_interrupt_still_removes_the_container(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    real = _runner._run

    def interrupting(cmd, *, name, **kw):
        if name == "pytest":
            raise KeyboardInterrupt
        return real(cmd, name=name, **kw)

    monkeypatch.setattr(_runner, "_run", interrupting)
    with pytest.raises(KeyboardInterrupt):
        run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert _names_removed(log) == _names_started(log) and len(_names_started(log)) == 1


@posix_only
def test_keyboard_interrupt_during_a_check_removes_the_container(tmp_path, monkeypatch):
    log = fake_docker_on_path(
        tmp_path, monkeypatch, run_body="kill -INT $PPID; sleep 5"
    )
    with contextlib.suppress(KeyboardInterrupt):
        run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert sorted(set(_names_removed(log))) == sorted(set(_names_started(log)))
    assert _names_started(log)


@posix_only
def test_smoke_only_run_uses_one_container(tmp_path, monkeypatch):
    # No tests at all: pytest still runs (and reports "no tests"), in the same container.
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    run_checks(FIXED, "", sandbox="docker", timeout=20, lint=False)
    assert len(_names_started(log)) == 1
    assert _names_removed(log) == _names_started(log)


@posix_only
def test_no_container_when_nothing_executes_code_is_not_needed(tmp_path, monkeypatch):
    # A syntax error skips smoke and pytest, so no container is started at all.
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    run_checks("def (:\n", TESTS, sandbox="docker", timeout=20, lint=False)
    assert _names_started(log) == []


@posix_only
def test_container_start_failure_is_a_clear_error(tmp_path, monkeypatch):
    log = fake_docker_on_path(tmp_path, monkeypatch, run_body="echo ok; exit 0")
    exe = tmp_path / "bin" / "docker"
    exe.write_text(
        exe.read_text().replace("echo cid; exit 0", "echo 'no space' >&2; exit 125")
    )
    with pytest.raises(_sandbox.ContainerStartError, match=r"no space.*--nosandbox"):
        run_checks(FIXED, TESTS, sandbox="docker", timeout=20, lint=False)
    assert len(_names_removed(log)) == 1  # the half-started container is cleaned up


def test_separate_results_keep_their_own_outcome_output_and_timing(monkeypatch, docker):
    outputs = {"smoke": (0, "smoke said hi"), "pytest": (1, "1 failed")}

    def fake_run(cmd, *, name, **kwargs):
        code, text = outputs.get(name, (0, ""))
        return CheckResult(
            name=name,
            passed=code == 0,
            returncode=code,
            output=text,
            duration_s=0.5 if name == "smoke" else 1.5,
        )

    monkeypatch.setattr(_runner, "_run", fake_run)
    report = run_checks(FIXED, TESTS, sandbox="docker", lint=False)
    by = {c.name: c for c in report.checks}
    assert by["smoke"].passed and by["smoke"].output.startswith("smoke said hi")
    assert not by["pytest"].passed and by["pytest"].output == "1 failed"
    assert by["smoke"].duration_s == 0.5 and by["pytest"].duration_s == 1.5
    assert [c.name for c in report.checks].count("smoke") == 1
