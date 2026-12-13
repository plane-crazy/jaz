"""The values ``jaz.forge`` passes around: constraints in, candidates and reports out.

Every type here renders through ``__str__`` on purpose. JAZ shows an input to the agent as
its ``str()`` (see the README's *Custom Tools*), so the text a ``RunReport`` renders *is* the
feedback the model reads on its next attempt — one definition serves the human reading the
CLI output and the agent repairing the script.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

_WEIGHTS = {
    "syntax": 1000,
    "imports": 100,
    "smoke": 10,
    "pytest": 10,
    "ruff": 1,
    "mypy": 1,
    "security": 1,
    "review": 5,
}
_PYTEST_COUNT = re.compile(r"(\d+) (?:failed|error)")

# The feedback a single check contributes is cut to this many characters (head and tail
# kept). A traceback's last lines carry the exception, its first lines the entry point;
# the middle of a 5,000-line pytest log only costs tokens.
_MAX_CHECK_OUTPUT = 6_000


def _clip(
    text: str, limit: int = _MAX_CHECK_OUTPUT, keep_from: str | None = None
) -> str:
    """Cut ``text`` to about ``limit`` characters, keeping its head and (more of) its tail.

    The tail gets 60% because that is where the verdict is: the last traceback lines, and for
    pytest the ``short test summary info`` block. With ``keep_from`` (that marker) the tail
    grows, up to 75%, so the whole last occurrence of the block survives.
    """
    if len(text) <= limit:
        return text
    tail = limit * 3 // 5
    if keep_from is not None:
        at = text.rfind(keep_from)
        if at != -1:
            at = text.rfind("\n", 0, at) + 1  # from the start of the marker's line
            tail = min(max(tail, len(text) - at), limit * 3 // 4)
    head = limit - tail
    omitted = len(text) - head - tail
    return (
        f"{text[:head].rstrip()}\n[... truncated {omitted} characters ...]\n"
        f"{text[len(text) - tail :].lstrip()}"
    )


@dataclass(frozen=True)
class Constraints:
    """What the generated script may rely on.

    Args:
        python_version: The Python version the script must run on, e.g. ``"3.12"``. Told to
            the model; the checks run on the interpreter ``run_checks`` is given.
        allowed_dependencies: Third-party distributions the script may import (e.g.
            ``["requests", "pyyaml"]``). ``None`` means no restriction is checked; an empty
            list means standard library only. ``pytest`` is always allowed in the tests.
        smoke_args: Command-line arguments for the smoke run (``python script.py *args``),
            which must exit 0. ``None`` (default) means *choose for me*: ``--help`` when the
            script uses argparse/optparse/click/typer (so a CLI that requires a file still
            passes), otherwise no arguments. ``()`` forces a run with no arguments.
        notes: Any other requirement, in plain words (style, no network access, ...).
    """

    python_version: str | None = None
    allowed_dependencies: Sequence[str] | None = None
    smoke_args: Sequence[str] | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        # Accept lists from callers but store tuples, so a Constraints is hashable/frozen.
        if self.allowed_dependencies is not None and not isinstance(
            self.allowed_dependencies, tuple
        ):
            object.__setattr__(
                self, "allowed_dependencies", tuple(self.allowed_dependencies)
            )
        if self.smoke_args is not None and not isinstance(self.smoke_args, tuple):
            object.__setattr__(self, "smoke_args", tuple(self.smoke_args))

    def __str__(self) -> str:
        lines = []
        if self.python_version:
            lines.append(f"- Target Python version: {self.python_version}")
        if self.allowed_dependencies is None:
            lines.append("- Dependencies: prefer the standard library")
        elif not self.allowed_dependencies:
            lines.append(
                "- Dependencies: standard library only (no third-party imports)"
            )
        else:
            deps = ", ".join(self.allowed_dependencies)
            lines.append(f"- Dependencies: standard library plus only: {deps}")
        if self.smoke_args is not None:
            shown = " ".join(self.smoke_args)
            lines.append(
                f"- Smoke run: the forge runs `python <script> {shown}`".rstrip()
                + "; it must exit with status 0"
            )
        else:
            lines.append(
                "- Smoke run (exit status must be 0): if the script uses argparse the forge "
                "runs `python <script> --help` (so required arguments are fine, but use "
                "argparse and keep `-h/--help` working); otherwise it runs `python <script>` "
                "with NO arguments, so then the script must print its usage and exit 0 when "
                "given none, and must not wait for input"
            )
        lines.append(
            "- Tests are run with pytest from the script's directory; import the script as "
            "`import <module>` and test its functions (and `main(argv)` if it has one), "
            "never by running it blindly"
        )
        if self.notes:
            lines.append(f"- Other requirements: {self.notes}")
        return "\n".join(lines)


@dataclass
class Candidate:
    """A complete Python script and the pytest tests for it.

    ``script`` is the full source of the script file; ``tests`` is the full source of a
    pytest test module that imports the script by its module name. ``notes`` is a short
    explanation of what changed and why (optional).
    """

    script: str
    tests: str
    notes: str = ""

    def __str__(self) -> str:
        # Rendered as readable source, not a one-line repr full of `\n` escapes: this is
        # how the agent sees a previous candidate. Read the fields themselves in the REPL.
        parts = [
            "--- script (read it as `.script`) ---",
            self.script.rstrip(),
            "--- tests (read it as `.tests`) ---",
            self.tests.rstrip() or "(none)",
        ]
        if self.notes:
            parts += ["--- notes ---", self.notes]
        return "\n".join(parts)


@dataclass
class CheckResult:
    """The outcome of one check (syntax, imports, smoke run, pytest, ruff, mypy)."""

    name: str
    passed: bool
    output: str = ""
    returncode: int | None = None
    skipped: bool = False
    duration_s: float = 0.0
    timed_out: bool = False
    #: Findings reported and fed back to the model but not counted as a failure (lint, by
    #: default). ``passed`` is true; ``output`` holds the findings.
    advisory: bool = False

    def __str__(self) -> str:
        if self.skipped:
            status = "SKIPPED"
        elif self.timed_out:
            status = "TIMED OUT"
        elif self.advisory:
            status = "ADVISORY"
        else:
            status = "PASSED" if self.passed else "FAILED"
        head = f"[{status}] {self.name}"
        if self.returncode is not None and not self.skipped:
            head += f" (exit code {self.returncode})"
        body = _clip(
            self.output.strip(),
            keep_from="short test summary info" if self.name == "pytest" else None,
        )
        return (
            f"{head}\n{body}" if body and (not self.passed or self.advisory) else head
        )


@dataclass
class RunReport:
    """Every check run against one candidate. ``passed`` is true iff no check failed."""

    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed or c.skipped for c in self.checks)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not (c.passed or c.skipped)]

    @property
    def score(self) -> int:
        """How bad this report is; lower is better (0 = everything passed).

        Failed checks are weighted by how much they block: a syntax error (nothing else
        could run) is worst, then a disallowed import, then smoke/pytest failures (pytest
        by the number of failing tests, capped), then strict lint/type findings. Used to
        keep the best candidate so far and repair from it instead of from a regression.
        """
        total = 0
        for c in self.failed:
            total += _WEIGHTS.get(c.name, 1)
            if c.name == "pytest":
                total += min(9, sum(int(n) for n in _PYTEST_COUNT.findall(c.output)))
        return total

    def __str__(self) -> str:
        summary = (
            "ALL CHECKS PASSED"
            if self.passed
            else (
                f"{len(self.failed)} CHECK(S) FAILED: "
                + ", ".join(c.name for c in self.failed)
            )
        )
        advisory = [c.name for c in self.checks if c.advisory]
        if advisory:
            summary += f" (advisory findings, not failures: {', '.join(advisory)})"
        return summary + "\n\n" + "\n\n".join(str(c) for c in self.checks)


Phase = Literal["generate", "repair", "baseline", "improve"]
Status = Literal["passed", "max_iterations", "budget_exhausted", "llm_error"]


@dataclass
class Iteration:
    """One round of the loop: what the model produced and what the checks said."""

    index: int
    phase: Phase
    candidate: Candidate | None
    report: RunReport | None
    error: str | None = None
    duration_s: float = 0.0
    #: The model's raw replies this round (direct mode), kept for diagnosis.
    replies: list[str] = field(default_factory=list)
    #: How the model was driven this round: ``"agent"`` (a JAZ invoke) or ``"direct"``.
    mode: str = "agent"
    #: Seconds spent in each phase of this round, in order, as ``(short name, seconds)``:
    #: ``("script", 14.2)``, ``("tests", 18.0)``, ``("checks", 0.6)``. Empty when unknown.
    phase_times: list[tuple[str, float]] = field(default_factory=list)
    #: Which model did this round's spec review (a label such as the model id), when a
    #: separate review model was used; ``None`` otherwise.
    review_model: str | None = None

    @property
    def passed(self) -> bool:
        return self.report is not None and self.report.passed

    def timing(self) -> str:
        """``32.8s``, or with the phases: ``32.8s: script 14.2s, tests 18.0s, checks 0.6s``."""
        total = f"{self.duration_s:.1f}s"
        if not self.phase_times:
            return total
        parts = ", ".join(f"{name} {secs:.1f}s" for name, secs in self.phase_times)
        return f"{total}: {parts}"


@dataclass
class ForgeResult:
    """The outcome of :func:`jaz.forge.generate` or :func:`jaz.forge.improve`.

    ``candidate`` is the last candidate that passed every check, or, if none did, the most
    recent one produced (``None`` only if the model produced nothing at all). ``iterations``
    holds every round, in order, including failed ones.
    """

    status: Status
    iterations: list[Iteration]
    candidate: Candidate | None
    script_name: str = "script.py"
    tests_name: str = ""
    error: str | None = None
    #: Test files the run created that must also be kept, ``{file name: source}`` — in
    #: improve mode without your own tests, the characterization tests written for the
    #: original script, which every later candidate had to keep passing.
    generated_locked_tests: dict[str, str] = field(default_factory=dict)
    #: Plain-words advice when something went wrong with the model (e.g. "try --mode direct").
    hints: list[str] = field(default_factory=list)
    #: ``SyntaxWarning`` texts raised by the model's own REPL code, kept off the terminal.
    repl_warnings: list[str] = field(default_factory=list)
    #: ``Iteration.index`` of ``candidate`` when it is the best-scoring one and nothing
    #: passed (else ``None``).
    best_index: int | None = None
    #: LLM calls the run made (agent REPL turns, direct replies and reviews), the budget it ran
    #: under (None = unlimited), and how many of the calls were spent in agent steps that
    #: ended without a result (gave up, ran out of REPL turns, hit the budget).
    calls_used: int | None = None
    calls_budget: int | None = None
    calls_wasted: int = 0

    def __post_init__(self) -> None:
        if not self.tests_name:
            self.tests_name = f"test_{Path(self.script_name).stem}.py"

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def files(self) -> dict[str, str]:
        """The files to keep, ``{file name: source}``: the script, its tests (if any) and
        any generated locked tests. Empty if no candidate was produced."""
        if self.candidate is None:
            return {}
        out = {self.script_name: self.candidate.script}
        if self.candidate.tests.strip():
            out[self.tests_name] = self.candidate.tests
        out.update(self.generated_locked_tests)
        return out

    def summary(self) -> str:
        lines = [f"status: {self.status} after {len(self.iterations)} iteration(s)"]
        for it in self.iterations:
            if it.error:
                outcome = f"error: {it.error.splitlines()[0] if it.error else ''}"
            elif it.report is None:
                outcome = "no report"
            elif it.report.passed:
                outcome = "all checks passed"
            else:
                outcome = "failed: " + ", ".join(c.name for c in it.report.failed)
            lines.append(
                f"  #{it.index} {it.phase} [{it.mode}]: {outcome} ({it.timing()})"
                + (f" [reviewed by {it.review_model}]" if it.review_model else "")
            )
        if self.error:
            lines.append(f"error: {self.error}")
        if self.best_index is not None and not self.passed:
            lines.append(
                f"best candidate so far: #{self.best_index} (fewest/least severe failures); "
                "it is the one returned and written with --write-failed"
            )
        if self.calls_used is not None:
            budget = f" of {self.calls_budget}" if self.calls_budget is not None else ""
            wasted = (
                f"; {self.calls_wasted} of them in agent steps that ended without a result"
                if self.calls_wasted
                else ""
            )
            lines.append(f"LLM calls: {self.calls_used}{budget} used{wasted}")
        lines.extend(f"hint: {h}" for h in self.hints)
        return "\n".join(lines)

    def save_history(self, directory: str | Path) -> Path:
        """Write every iteration's script, tests and report under ``directory``.

        Layout: ``iteration_<n>/{<script>, test_<script>, report.txt}`` plus a top-level
        ``history.json`` with the structured record. Returns the directory.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for it in self.iterations:
            d = root / f"iteration_{it.index:02d}_{it.phase}"
            d.mkdir(exist_ok=True)
            if it.candidate is not None:
                (d / self.script_name).write_text(it.candidate.script, encoding="utf-8")
                (d / self.tests_name).write_text(it.candidate.tests, encoding="utf-8")
                if it.candidate.notes:
                    (d / "notes.txt").write_text(it.candidate.notes, encoding="utf-8")
            if it.report is not None:
                (d / "report.txt").write_text(str(it.report), encoding="utf-8")
            if it.error:
                (d / "error.txt").write_text(it.error, encoding="utf-8")
            if it.replies:
                sep = "\n\n" + "=" * 70 + "\n\n"
                (d / "replies.txt").write_text(sep.join(it.replies), encoding="utf-8")
        record = {
            "status": self.status,
            "error": self.error,
            "hints": self.hints,
            "script_name": self.script_name,
            "best_index": self.best_index,
            "iterations": [
                {k: v for k, v in asdict(it).items() if k != "replies"}
                for it in self.iterations
            ],
        }
        (root / "history.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        return root


@dataclass(frozen=True)
class PhaseEvent:
    """What a forge run is doing right now, sent to ``on_phase`` as it changes.

    ``iteration`` is 1-based and ``max_iterations`` the run's limit; ``mode`` is ``"agent"``
    or ``"direct"``; ``label`` is a short human phrase such as ``"generating script"``,
    ``"repairing script"`` or ``"running checks (pytest)"``.
    """

    iteration: int
    max_iterations: int
    mode: str
    label: str

    def __str__(self) -> str:
        return f"[{self.iteration}/{self.max_iterations}] {self.label} ({self.mode})"
