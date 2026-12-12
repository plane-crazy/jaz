"""Run the generated code inside a hardened, throwaway Docker container.

Only the steps that *execute* generated code go through here: the ``smoke`` run and
``pytest``. The static checks (``syntax``, ``imports``, ``ruff``, ``mypy``) only read the
source and stay on the host, with the host's tool versions and speed.

Each container is started with ``docker run --rm`` and:

- ``--network=none``: no network at all;
- ``--read-only`` root filesystem, plus a small ``--tmpfs /tmp`` (what ``tmp_path`` uses);
- the temporary workspace mounted **read-only** at ``/work`` (the script cannot modify its
  own tests or leave files behind; it can still write under ``/tmp``);
- ``--cap-drop=ALL``, ``--security-opt=no-new-privileges`` and an unprivileged user
  (``65534:65534``, "nobody");
- ``--pids-limit=256``, ``--memory=1g`` and ``--cpus=2`` against fork bombs and runaways;
- an empty environment apart from a few fixed variables: none of the host's variables (and so
  none of its credentials) are passed in.

This is a much stronger boundary than a plain subprocess, but it is still only as strong as
Docker's own isolation; it is not a guarantee against a kernel or runtime vulnerability.

Windows and Linux: the same ``docker`` CLI commands work against Docker Desktop (Windows
paths such as ``C:\\Users\\...\\Temp`` are bind-mounted as they are) and against a Linux
daemon. On a Linux host with SELinux enforcing, the mount gets the ``z`` label option.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Self

#: The image used when none is given; built on first use (see :func:`ensure_docker_sandbox`).
DEFAULT_IMAGE = "jaz-forge-sandbox:py312"

_DOCKERFILE = "FROM python:3.12-slim\nRUN pip install --no-cache-dir pytest\n"

#: Where the workspace is mounted, and the scratch directory, inside the container.
WORKDIR = "/work"
TMPDIR = "/tmp"
PYTEST_BASETEMP = "/tmp/pytest-tmp"

_NO_DOCKER = (
    "Docker was not found on PATH. Install Docker (Docker Desktop on Windows) and start it, "
    "or pass --nosandbox to run generated code unsandboxed on this machine."
)
_NO_DAEMON = (
    "Docker is installed but its daemon is not reachable ({why}). Start Docker Desktop (on "
    'Windows: wait until it says "Engine running") or the Docker daemon, or pass '
    "--nosandbox to run generated code unsandboxed on this machine."
)

# Images that already passed the preflight in this process; the check is not repeated.
_READY: set[str] = set()


class SandboxError(RuntimeError):
    """Docker is missing, stopped, or lacks the sandbox image."""


def _docker_exe() -> str | None:
    """Where the ``docker`` CLI is, or None."""
    return shutil.which("docker")


def _docker(
    *args: str, timeout: float, stdin_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        input=stdin_text,
        timeout=timeout,
        stdin=subprocess.DEVNULL if stdin_text is None else None,
        check=False,
    )


def _first_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else "no message"


def ensure_docker_sandbox(
    image: str | None = None,
    *,
    status: Callable[[str], None] | None = None,
) -> str:
    """Check that sandboxed runs can work, and return the image name to use.

    1. The ``docker`` CLI is on ``PATH`` and ``docker info`` succeeds (the daemon is up).
    2. ``docker image inspect`` finds ``image``. If it is missing and ``image`` is the default
       one, it is built once from a minimal Dockerfile (``python:3.12-slim`` + pytest) and
       ``status`` is told why this takes a moment. A missing custom image is an error.

    Raises :class:`SandboxError` with a plain-words message otherwise; the message names the
    ``--nosandbox`` escape hatch. A successful check is remembered for the process.
    """
    image = image or DEFAULT_IMAGE
    if image in _READY:
        return image
    say = status or (lambda msg: print(msg, file=sys.stderr))
    if _docker_exe() is None:
        raise SandboxError(_NO_DOCKER)
    try:
        info = _docker("info", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(_NO_DAEMON.format(why=type(exc).__name__)) from exc
    if info.returncode != 0:
        raise SandboxError(
            _NO_DAEMON.format(why=_first_line(info.stderr or info.stdout))
        )
    try:
        found = _docker("image", "inspect", image, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(_NO_DAEMON.format(why=type(exc).__name__)) from exc
    if not found:
        if image != DEFAULT_IMAGE:
            raise SandboxError(
                f"sandbox image {image!r} was not found. Build or pull it first, use the "
                f"default image ({DEFAULT_IMAGE}, built automatically), or pass --nosandbox."
            )
        say(
            f"sandbox: building image {image} (first run only; needs network access to "
            "pull python:3.12-slim and pytest)..."
        )
        try:
            build = _docker(
                "build", "-t", image, "-", timeout=900, stdin_text=_DOCKERFILE
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxError(
                f"building the sandbox image {image} failed: {type(exc).__name__}"
            ) from exc
        if build.returncode != 0:
            raise SandboxError(
                f"building the sandbox image {image} failed: "
                f"{_first_line(build.stderr or build.stdout)}. Check your network and "
                "Docker, or pass --nosandbox."
            )
    _READY.add(image)
    return image


def container_name() -> str:
    """A unique name, so a timed-out container can be removed by name."""
    return f"jaz-forge-{uuid.uuid4().hex[:12]}"


def remove_container(name: str) -> None:
    """``docker rm -f <name>``: stop and delete a container; never raises."""
    try:
        _docker("rm", "-f", name, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _selinux_enforcing() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        return Path("/sys/fs/selinux/enforce").read_text().strip() == "1"
    except OSError:
        return False


def make_readable(workdir: Path) -> None:
    """Let the container's unprivileged user read the workspace (POSIX hosts).

    A temporary directory is created ``0700`` and the container runs as ``nobody``.
    """
    if os.name != "posix":
        return
    workdir.chmod(0o755)
    for path in workdir.iterdir():
        path.chmod(0o755 if path.is_dir() else 0o644)


def _base_args(workdir: Path, name: str, selinux: bool | None) -> list[str]:
    """``docker run`` options shared by every sandbox container (all the hardening)."""
    mount = f"{Path(workdir).resolve()}:{WORKDIR}:ro"
    if selinux if selinux is not None else _selinux_enforcing():
        mount += ",z"
    return [
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--memory=1g",
        "--cpus=2",
        "--tmpfs",
        f"{TMPDIR}:rw,nosuid,size=256m",
        "--user",
        "65534:65534",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONIOENCODING=utf-8",
        "-e",
        f"PYTHONPATH={WORKDIR}",
        "-e",
        f"HOME={TMPDIR}",
        "-e",
        f"TMPDIR={TMPDIR}",
        "-v",
        mount,
        "-w",
        WORKDIR,
    ]


def docker_run_command(
    argv: Sequence[str],
    *,
    workdir: Path,
    image: str,
    name: str,
    selinux: bool | None = None,
) -> list[str]:
    """The full ``docker run --rm ...`` command line that runs ``argv`` once in the sandbox.

    ``argv`` is what runs inside the container (e.g. ``["python", "script.py", "--help"]``),
    with ``workdir`` (a host directory) mounted read-only as the working directory.
    """
    return ["docker", "run", "--rm", *_base_args(workdir, name, selinux), image, *argv]


#: What keeps a detached container alive between ``docker exec`` calls.
IDLE_COMMAND = ["python", "-c", "import time; time.sleep(86400)"]

_CLEAR_TMP_CODE = """
import os, shutil
for n in os.listdir("/tmp"):
    p = os.path.join("/tmp", n)
    if os.path.isdir(p) and not os.path.islink(p):
        shutil.rmtree(p, ignore_errors=True)
    else:
        try:
            os.remove(p)
        except OSError:
            pass
"""

#: Clears everything in the container's ``/tmp`` (run as the container's own user).
CLEAR_TMP_COMMAND = ["python", "-c", _CLEAR_TMP_CODE]


class ContainerStartError(SandboxError):
    """The sandbox container could not be started."""


class SandboxContainer:
    """One hardened container, shared by the smoke run and pytest of one ``run_checks`` call.

    It is started detached and kept alive by an idle process; each check runs inside it with
    ``docker exec``, so both share one container start instead of one each. ``docker rm -f``
    removes it when the ``with`` block ends, whatever happened inside (a failure, a timeout,
    ``KeyboardInterrupt``).

    A check that times out may leave its process running inside the container, so the
    container is thrown away and a fresh one started before the next check
    (:meth:`discard`); :meth:`reset_tmp` empties ``/tmp`` between checks so nothing the smoke
    run left there reaches pytest.
    """

    def __init__(
        self,
        workdir: Path,
        image: str,
        *,
        selinux: bool | None = None,
    ) -> None:
        self.workdir = Path(workdir)
        self.image = image
        self.selinux = selinux
        self.name = ""
        self.alive = False
        self.started = 0  # how many containers were started (1, plus one per discard)

    def start_command(self) -> list[str]:
        return [
            "docker",
            "run",
            "--detach",
            *_base_args(self.workdir, self.name, self.selinux),
            self.image,
            *IDLE_COMMAND,
        ]

    def exec_command(self, argv: Sequence[str]) -> list[str]:
        """``docker exec`` of ``argv`` inside this container."""
        return ["docker", "exec", "-w", WORKDIR, self.name, *argv]

    def _start(self) -> None:
        self.name = container_name()
        self.started += 1
        try:
            done = _docker(*self.start_command()[1:], timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            remove_container(self.name)
            raise ContainerStartError(
                f"could not start the sandbox container: {type(exc).__name__}. Check Docker, "
                "or pass --nosandbox."
            ) from exc
        if done.returncode != 0:
            remove_container(self.name)
            raise ContainerStartError(
                f"could not start the sandbox container: "
                f"{_first_line(done.stderr or done.stdout)}. Check Docker, or pass --nosandbox."
            )
        self.alive = True

    def __enter__(self) -> Self:
        self._start()
        return self

    def close(self) -> None:
        if self.alive:
            remove_container(self.name)
        self.alive = False

    def __exit__(self, *exc: object) -> None:
        self.close()

    def discard(self) -> None:
        """Remove this container (a timed-out check may have left processes in it)."""
        self.close()

    def ensure_running(self) -> None:
        if not self.alive:
            self._start()

    def reset_tmp(self) -> bool:
        """Empty ``/tmp`` in the container; False if that failed."""
        if not self.alive:
            return True  # a fresh container gets a fresh /tmp
        try:
            done = _docker(*self.exec_command(CLEAR_TMP_COMMAND)[1:], timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return done.returncode == 0


@contextlib.contextmanager
def sandbox_container(workdir: Path, image: str) -> Iterator[SandboxContainer]:
    with SandboxContainer(workdir, image) as box:
        yield box


def advice(returncode: int | None) -> str:
    """A sentence for exit codes that mean the container, not the script, failed."""
    if returncode == 137:
        return (
            "\n[sandbox: the process was killed (exit 137), most likely for using more than "
            "the 1 GB memory limit or too many processes (limit 256)]"
        )
    if returncode in (125, 126, 127):
        return (
            f"\n[sandbox: docker itself failed (exit {returncode}); the message above is "
            "docker's. If the daemon stopped, restart it or pass --nosandbox]"
        )
    return ""
