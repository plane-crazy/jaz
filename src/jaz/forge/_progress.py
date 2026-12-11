"""The live status line ``jaz-forge`` draws on ``stderr`` while a run is going.

On a terminal the line looks like ``| [1/5] generating script (direct)... 14.2s``: an ASCII
spinner, the current phase and a live elapsed timer, redrawn about five times a second from a
daemon thread. Before any permanent output (an iteration result, the summary, an error) the
line is wiped with ``\\r`` + spaces + ``\\r``, so the scrollback stays clean.

Everything drawn is plain ASCII, so Windows consoles with a legacy code page (cp1252) cannot
fail on it. When ``stderr`` is not a terminal (piped, redirected, tests) no ``\\r`` frames are
written at all: each phase change is printed once as a plain line instead.

The thread is always stopped and joined by :meth:`ProgressDisplay.stop`, which the CLI calls
from a ``finally`` block.
"""

from __future__ import annotations

import contextlib
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING, Self, TextIO

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._types import PhaseEvent

_FRAMES = "|/-\\"
_INTERVAL = 0.2  # seconds between redraws (~5 per second)


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


class ProgressDisplay:
    """Draws phase updates; use as a context manager or call :meth:`stop` in ``finally``."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        enabled: bool = True,
        interval: float = _INTERVAL,
        clock=time.monotonic,
    ) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self.interval = interval
        self.clock = clock
        try:
            self.live = bool(enabled and self.stream.isatty())
        except Exception:  # noqa: BLE001 - a stream without isatty is treated as not a terminal
            self.live = False
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._label: str | None = None
        self._since = self.clock()
        self._frame = 0
        self._drawn = 0  # width of the status line currently on screen
        self._last_static: str | None = None

    # --- lifecycle ---------------------------------------------------------------

    def start(self) -> ProgressDisplay:
        if self.live and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name="jaz-forge-progress", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the redraw thread, join it and wipe the status line. Safe to call twice."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._label = None
            self._clear()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # --- updates -----------------------------------------------------------------

    def update(self, event: PhaseEvent) -> None:
        """``on_phase`` callback: show ``event`` as the current phase."""
        if not self.enabled:
            return
        label = _ascii(str(event))
        with self._lock:
            self._label = label
            self._since = self.clock()
            if self.live:
                self._draw()
            elif label != self._last_static:
                self._last_static = label
                self._write(f"{label}...\n")

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Wipe the status line for the duration, so permanent output prints cleanly."""
        with self._lock:
            self._clear()
            yield

    def print(self, text: str, *, file: TextIO | None = None) -> None:
        """Print a permanent line, clearing the status line first."""
        with self._lock:
            self._clear()
            print(text, file=file or self.stream)

    # --- drawing -----------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            with self._lock:
                if self._label is not None:
                    self._frame += 1
                    self._draw()

    def render(self) -> str:
        assert self._label is not None
        elapsed = self.clock() - self._since
        return f"{_FRAMES[self._frame % len(_FRAMES)]} {self._label}... {elapsed:.1f}s"

    def _draw(self) -> None:
        if self._label is None:
            return
        width = max(20, shutil.get_terminal_size((80, 24)).columns)
        line = self.render()[: width - 1]
        pad = " " * max(0, self._drawn - len(line))
        self._write("\r" + line + pad)
        self._drawn = len(line)

    def _clear(self) -> None:
        if self.live and self._drawn:
            self._write("\r" + " " * self._drawn + "\r")
        self._drawn = 0

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:  # noqa: BLE001 - a closed/broken stderr must not break the run
            self.live = False
            self.enabled = False
