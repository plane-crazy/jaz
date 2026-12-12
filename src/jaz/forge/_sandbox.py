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

import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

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


def docker_run_command(
    argv: Sequence[str],
    *,
    workdir: Path,
    image: str,
    name: str,
    selinux: bool | None = None,
) -> list[str]:
    """The full ``docker run ...`` command line that runs ``argv`` in the sandbox.

    ``argv`` is what runs inside the container (e.g. ``["python", "script.py", "--help"]``),
    with ``workdir`` (a host directory) mounted read-only as the working directory.
    """
    mount = f"{Path(workdir).resolve()}:{WORKDIR}:ro"
    if selinux if selinux is not None else _selinux_enforcing():
        mount += ",z"
    return [
        "docker",
        "run",
        "--rm",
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
        image,
        *argv,
    ]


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
