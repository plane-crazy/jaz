"""The generate → test → repair loop, built from JAZ's own primitives.

Each model step is one ``jaz.invoke``: the spec, the previous candidate and the run report
are keyword inputs (rendered by their ``__str__``), ``ReturnType`` fixes what comes back
(a ``str`` script, or a :class:`Candidate`), and the ambient values every step shares — the
``constraints`` and, with ``self_check``, the ``run_checks`` tool — are bound once with
``jaz.scope`` so any sub-invoke the agent starts sees them too. The loop around the invokes
is deterministic Python: run the checks, record the iteration, feed the report back.

Budgets use the stock hooks: one ``BudgetPool`` around the whole run (cost in USD and/or
LLM calls across every invoke and sub-invoke), and an optional ``IterationLimit`` per invoke
so a single step cannot spin forever.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._config import ConfigOverride, get_config
from .._invoke import invoke
from .._scope import scope
from ..exceptions import BudgetPoolExhaustedError, LLMError
from ..hooks import BudgetPool, IterationLimit, ReturnType
from . import _prompts
from ._runner import run_checks
from ._types import Candidate, Constraints, ForgeResult, Iteration, Phase, RunReport

if TYPE_CHECKING:
    from ..llm import BaseLLM


class _Settings:
    """Everything one forge run holds fixed; one instance per run."""

    def __init__(
        self,
        *,
        script_name: str,
        constraints: Constraints,
        llm: BaseLLM | None,
        max_iterations: int,
        max_agent_turns: int | None,
        cost_budget: float | None,
        calls_budget: int | None,
        timeout: float,
        run_script: bool,
        lint: bool,
        typecheck: bool,
        python: str | None,
        self_check: bool,
        on_iteration: Callable[[Iteration], None] | None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if not script_name.endswith(".py") or not Path(script_name).stem.isidentifier():
            raise ValueError(
                f"script_name must be an importable module file such as 'script.py', "
                f"got {script_name!r}"
            )
        self.script_name = script_name
        self.module = Path(script_name).stem
        self.constraints = constraints
        self.llm = llm
        self.max_iterations = max_iterations
        self.max_agent_turns = max_agent_turns
        self.cost_budget = cost_budget
        self.calls_budget = calls_budget
        self.timeout = timeout
        self.run_script = run_script
        self.lint = lint
        self.typecheck = typecheck
        self.python = python
        self.self_check = self_check
        self.on_iteration = on_iteration
        self.tests_name = f"test_{self.module}.py"
        self.locked: dict[str, str] = {}

    def check(self, candidate: Candidate) -> RunReport:
        return run_checks(
            candidate.script,
            candidate.tests,
            script_name=self.script_name,
            tests_name=self.tests_name,
            extra_test_files=self.locked,
            constraints=self.constraints,
            timeout=self.timeout,
            run_script=self.run_script,
            lint=self.lint,
            typecheck=self.typecheck,
            python=self.python,
        )

    def hooks(self) -> tuple[Any, ...]:
        if self.max_agent_turns is None:
            return ()
        return (IterationLimit(self.max_agent_turns),)

    def task(self, text: str) -> str:
        text = text.replace("{module}", self.module)
        if self.self_check:
            text += "\n\n" + _prompts.SELF_CHECK
        return text

    def ambient(self) -> ExitStack:
        """Open the run-wide context: LLM override, budget pool, scoped inputs."""
        stack = ExitStack()
        if self.llm is not None:
            stack.enter_context(ConfigOverride(llm=self.llm))
        if self.cost_budget is not None or self.calls_budget is not None:
            stack.enter_context(
                BudgetPool(cost_budget=self.cost_budget, calls_budget=self.calls_budget)
            )
        bound: dict[str, object] = {"constraints": self.constraints}
        if self.self_check:
            bound["run_checks"] = self._self_check_tool()
        stack.enter_context(scope(**bound))
        try:
            # Fail fast on a missing/invalid LLM config rather than recording it as
            # `max_iterations` failed iterations.
            get_config()
        except BaseException:
            stack.close()
            raise
        return stack

    def _self_check_tool(self) -> Callable[[str, str], RunReport]:
        settings = self

        def run_checks(script: str, tests: str) -> RunReport:
            """Run the script and its tests the way they will be judged; returns the report."""
            return settings.check(Candidate(script=script, tests=tests))

        return run_checks


def write_script(
    spec: str, *, constraints: Constraints | None = None, script_name: str = "script.py"
) -> str:
    """One invoke: a complete script for ``spec``, as source text (no checks run).

    Uses whatever LLM is configured (``jaz.configure`` / ``jaz.ConfigOverride``).
    """
    with scope(constraints=constraints or Constraints()):
        return invoke(
            ReturnType(str),
            task=_prompts.WRITE_SCRIPT,
            spec=spec,
            script_name=script_name,
        )


def write_tests(spec: str, script: str, *, script_name: str = "script.py") -> str:
    """One invoke: a pytest module for ``script`` (which implements ``spec``)."""
    return invoke(
        ReturnType(str),
        task=_prompts.WRITE_TESTS.replace("{module}", Path(script_name).stem),
        spec=spec,
        script=script,
        script_name=script_name,
    )


def _record(
    s: _Settings,
    history: list[Iteration],
    phase: Phase,
    start: float,
    candidate: Candidate | None,
    report: RunReport | None,
    error: str | None = None,
) -> Iteration:
    it = Iteration(
        index=len(history) + 1,
        phase=phase,
        candidate=candidate,
        report=report,
        error=error,
        duration_s=time.monotonic() - start,
    )
    history.append(it)
    if s.on_iteration is not None:
        s.on_iteration(it)
    return it


def _error_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def _finish(
    s: _Settings,
    history: list[Iteration],
    status: str,
    error: str | None = None,
    generated_locked: dict[str, str] | None = None,
) -> ForgeResult:
    passed = [it for it in history if it.passed and it.phase != "baseline"]
    produced = [
        it for it in history if it.candidate is not None and it.phase != "baseline"
    ]
    if passed:
        candidate = passed[-1].candidate
    elif produced:
        candidate = produced[-1].candidate
    else:
        candidate = None
    return ForgeResult(
        status=status,  # type: ignore[arg-type]
        iterations=history,
        candidate=candidate,
        script_name=s.script_name,
        tests_name=s.tests_name,
        error=error,
        generated_locked_tests=generated_locked or {},
    )


def _step(
    s: _Settings,
    history: list[Iteration],
    phase: Phase,
    produce: Callable[[], Candidate],
) -> tuple[Iteration | None, str | None]:
    """Run one model step plus checks. Returns (iteration, stop status or None)."""
    start = time.monotonic()
    try:
        candidate = produce()
    except BudgetPoolExhaustedError as exc:
        _record(s, history, phase, start, None, None, _error_text(exc))
        return None, "budget_exhausted"
    except LLMError as exc:
        _record(s, history, phase, start, None, None, _error_text(exc))
        return None, "llm_error"
    except Exception as exc:  # noqa: BLE001 - any agent-side failure is one failed iteration
        # The agent raised (its own `raise` propagates out of `invoke` as itself), ran out
        # of turns, or never returned the right type: a failed iteration, not a failed run —
        # the next one starts over from the last candidate. Configuration errors cannot land
        # here: `ambient()` checks the config before the first step.
        return _record(s, history, phase, start, None, None, _error_text(exc)), None
    report = s.check(candidate)
    return _record(s, history, phase, start, candidate, report), None


def _last_checked(history: list[Iteration]) -> Iteration | None:
    for it in reversed(history):
        if it.candidate is not None and it.report is not None:
            return it
    return None


def generate(
    spec: str,
    *,
    constraints: Constraints | None = None,
    script_name: str = "script.py",
    llm: BaseLLM | None = None,
    max_iterations: int = 5,
    max_agent_turns: int | None = 15,
    cost_budget: float | None = None,
    calls_budget: int | None = None,
    timeout: float = 60.0,
    run_script: bool = True,
    lint: bool = True,
    typecheck: bool = False,
    python: str | None = None,
    self_check: bool = False,
    on_iteration: Callable[[Iteration], None] | None = None,
) -> ForgeResult:
    """Generate a script and its pytest tests from ``spec``, then repair until green.

    Iteration 1 writes the script (one invoke) and, separately, its tests (another invoke,
    which sees the spec and the script). Each later iteration hands the model the previous
    candidate and its :class:`RunReport` and asks for a fixed :class:`Candidate`. The loop
    stops when every check passes, after ``max_iterations`` iterations, or when the
    ``BudgetPool`` (``cost_budget`` USD / ``calls_budget`` LLM calls, whole run) runs out.

    The candidate's code runs on this machine in a subprocess with a timeout — not a
    sandbox. See :mod:`jaz.forge`.

    Args:
        spec: What the script should do, in natural language.
        constraints: Python version, allowed dependencies, smoke-run arguments, notes.
        script_name: File name of the script; its stem is the module tests import.
        llm: Backend to use for this run; default is the globally configured one.
        max_iterations: Total iterations, the first included.
        max_agent_turns: Per-invoke cap on agent turns (``IterationLimit``); ``None`` = none.
        cost_budget: USD ceiling for the whole run (needs a backend that reports cost).
        calls_budget: LLM-call ceiling for the whole run.
        timeout: Seconds per subprocess (smoke run, pytest, ruff, mypy).
        run_script: Whether to smoke-run the script.
        lint: Run ruff when it is installed. ``typecheck``: run mypy when installed.
        python: Interpreter for the checks (needs pytest); default this one.
        self_check: Give the agent a ``run_checks(script, tests)`` tool so it can test
            inside its own turn before returning (more LLM turns, fewer iterations).
        on_iteration: Called with each :class:`Iteration` as it is recorded.

    Returns:
        A :class:`ForgeResult` with every iteration's candidate and report.
    """
    s = _Settings(
        script_name=script_name,
        constraints=constraints or Constraints(),
        llm=llm,
        max_iterations=max_iterations,
        max_agent_turns=max_agent_turns,
        cost_budget=cost_budget,
        calls_budget=calls_budget,
        timeout=timeout,
        run_script=run_script,
        lint=lint,
        typecheck=typecheck,
        python=python,
        self_check=self_check,
        on_iteration=on_iteration,
    )
    history: list[Iteration] = []

    def first() -> Candidate:
        script = invoke(
            ReturnType(str),
            *s.hooks(),
            task=s.task(_prompts.WRITE_SCRIPT),
            spec=spec,
            script_name=s.script_name,
        )
        tests = invoke(
            ReturnType(str),
            *s.hooks(),
            task=s.task(_prompts.WRITE_TESTS),
            spec=spec,
            script=script,
            script_name=s.script_name,
        )
        return Candidate(script=script, tests=tests)

    def repair(prev: Iteration) -> Callable[[], Candidate]:
        def run() -> Candidate:
            return invoke(
                ReturnType(Candidate),
                *s.hooks(),
                task=s.task(_prompts.REPAIR + "\n\n" + _prompts.CANDIDATE_RULES),
                spec=spec,
                previous=prev.candidate,
                report=prev.report,
                script_name=s.script_name,
            )

        return run

    with s.ambient():
        while len(history) < s.max_iterations:
            prev = _last_checked(history)
            if prev is None:
                it, stop = _step(s, history, "generate", first)
            else:
                it, stop = _step(s, history, "repair", repair(prev))
            if stop:
                return _finish(s, history, stop, history[-1].error)
            if it is not None and it.passed:
                return _finish(s, history, "passed")
    return _finish(s, history, "max_iterations")


def improve(
    script: str,
    tests: str | None = None,
    *,
    goal: str = "Refactor for clarity, robustness and maintainability without changing behavior.",
    constraints: Constraints | None = None,
    script_name: str = "script.py",
    tests_name: str | None = None,
    llm: BaseLLM | None = None,
    max_iterations: int = 5,
    max_agent_turns: int | None = 15,
    cost_budget: float | None = None,
    calls_budget: int | None = None,
    timeout: float = 60.0,
    run_script: bool = True,
    lint: bool = True,
    typecheck: bool = False,
    python: str | None = None,
    self_check: bool = False,
    on_iteration: Callable[[Iteration], None] | None = None,
) -> ForgeResult:
    """Improve an existing script toward ``goal`` while its tests stay green.

    ``tests`` (your existing pytest module, saved as ``tests_name``, default
    ``test_<stem>.py``) is **locked**: every candidate is run against it unchanged, and the
    model cannot edit it. New tests the model writes for what ``goal`` adds go in a separate
    module, ``test_<stem>_extra.py``. Without ``tests``, the run first writes
    characterization tests that pin the script's current behavior ("baseline" iterations,
    repaired until they pass against the original), then locks those.

    Other arguments are as for :func:`generate`. ``result.files()`` lists what to write
    back: the improved script, the extra tests, and generated locked tests if any.
    """
    module = Path(script_name).stem
    s = _Settings(
        script_name=script_name,
        constraints=constraints or Constraints(),
        llm=llm,
        max_iterations=max_iterations,
        max_agent_turns=max_agent_turns,
        cost_budget=cost_budget,
        calls_budget=calls_budget,
        timeout=timeout,
        run_script=run_script,
        lint=lint,
        typecheck=typecheck,
        python=python,
        self_check=self_check,
        on_iteration=on_iteration,
    )
    locked_name = tests_name or f"test_{module}.py"
    s.tests_name = f"test_{module}_extra.py"
    history: list[Iteration] = []
    generated_locked: dict[str, str] = {}

    with s.ambient():
        if tests is None:
            # Baseline: the original script is fixed; only the tests may change. While
            # building them, they are the candidate's own tests (nothing is locked yet).
            s.tests_name = locked_name

            def characterize() -> Candidate:
                t = invoke(
                    ReturnType(str),
                    *s.hooks(),
                    task=s.task(_prompts.CHARACTERIZE),
                    script=script,
                    script_name=script_name,
                )
                return Candidate(script=script, tests=t)

            def fix_tests(prev: Iteration) -> Callable[[], Candidate]:
                def run() -> Candidate:
                    c = invoke(
                        ReturnType(Candidate),
                        *s.hooks(),
                        task=s.task(
                            _prompts.FIX_TESTS_ONLY + "\n\n" + _prompts.CANDIDATE_RULES
                        ),
                        previous=prev.candidate,
                        report=prev.report,
                        script_name=script_name,
                    )
                    return Candidate(script=script, tests=c.tests, notes=c.notes)

                return run

            while True:
                if len(history) >= s.max_iterations:
                    return _finish(
                        s,
                        history,
                        "max_iterations",
                        "could not write passing characterization tests",
                    )
                prev = _last_checked(history)
                it, stop = _step(
                    s,
                    history,
                    "baseline",
                    characterize if prev is None else fix_tests(prev),
                )
                if stop:
                    return _finish(s, history, stop, history[-1].error)
                if it is not None and it.passed:
                    tests = it.candidate.tests  # type: ignore[union-attr]
                    generated_locked = {locked_name: tests}
                    break
            s.tests_name = f"test_{module}_extra.py"

        s.locked = {locked_name: tests}
        current = Candidate(script=script, tests="")
        improve_start = len(history)

        def attempt(
            cur: Candidate, report: RunReport | None
        ) -> Callable[[], Candidate]:
            def run() -> Candidate:
                return invoke(
                    ReturnType(Candidate),
                    *s.hooks(),
                    task=s.task(_prompts.IMPROVE + "\n\n" + _prompts.CANDIDATE_RULES),
                    goal=goal,
                    current=cur,
                    locked_tests=tests,
                    report=report,
                    script_name=script_name,
                )

            return run

        while len(history) < s.max_iterations:
            prev = _last_checked(history[improve_start:])
            cur, report = (
                (current, None) if prev is None else (prev.candidate, prev.report)
            )
            phase: Phase = "improve" if prev is None else "repair"
            it, stop = _step(s, history, phase, attempt(cur, report))  # type: ignore[arg-type]
            if stop:
                return _finish(s, history, stop, history[-1].error, generated_locked)
            if it is not None and it.passed:
                return _finish(s, history, "passed", generated_locked=generated_locked)
    return _finish(s, history, "max_iterations", generated_locked=generated_locked)
