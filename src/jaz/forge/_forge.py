"""The generate → test → repair loop, built from JAZ's own primitives.

Every model step returns **one file's source as a plain ``str``** (a script, or a pytest
module). Two ways to drive the model, chosen with ``mode=``:

``"agent"``
    Each step is one ``jaz.invoke``: the spec, the previous script/tests and the run report
    are keyword inputs (rendered by their ``__str__``), ``ReturnType(str)`` fixes what comes
    back, the values every step shares (``constraints`` and, with ``self_check``, a
    ``run_checks`` tool) are bound once with ``jaz.scope``, and ``IterationLimit`` /
    ``BudgetPool`` cap turns and spend. Best with strong hosted models.
``"direct"``
    Each step is one plain chat completion asking for the file in a fenced ```python block,
    which is then extracted. No REPL, so it suits small and local models.
``"auto"`` (default)
    ``direct`` when the backend looks local (a custom ``api_base``, an ``ollama/…``,
    ``lm_studio/…`` or ``hosted_vllm/…`` route, SGLang), ``agent`` otherwise; and if the agent
    REPL itself fails a step (the model raises, never returns, hits a forbidden builtin) it
    switches to ``direct`` for the rest of the run.

The loop around the steps is deterministic Python: run the checks, record the iteration,
feed the report back.
"""

from __future__ import annotations

import ast
import logging
import re
import time
import traceback
from collections.abc import Callable, Collection, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

logger = logging.getLogger(__name__)

from .._config import ConfigOverride, get_config
from .._invoke import invoke
from .._scope import scope
from ..exceptions import (
    BadRequestError,
    BudgetPoolExhaustedError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    LLMError,
)
from ..hooks import BudgetPool, IterationLimit, ReturnType
from . import _prompts
from ._coach import ReplCoach, hint_for, is_give_up, quiet_repl_warnings
from ._direct import (
    Meter,
    NoCodeError,
    RefusalError,
    TruncatedReplyError,
    extract_code,
    is_empty_tests,
    looks_local,
    parse_review,
    render_messages,
    render_review_messages,
    truncation_message,
    with_refusal_clarification,
)
from ._fixes import narrow_chmod_masks
from ._runner import SECURITY_FIXES, autofix_sources, run_checks
from ._sandbox import ensure_docker_sandbox
from ._types import (
    Candidate,
    CheckResult,
    Constraints,
    ForgeResult,
    Iteration,
    Phase,
    PhaseEvent,
    RunReport,
)

if TYPE_CHECKING:
    from ..llm import BaseLLM

Mode = Literal["auto", "agent", "direct"]

#: Default per-step agent turn cap. A step that goes right takes 1-2 turns (the model returns
#: the file at once); on a slow local model each wasted turn costs minutes, so 6 is generous.
DEFAULT_MAX_AGENT_TURNS = 10

#: Fewest LLM calls that must be left for the forge to retry a step that gave up: a step that
#: goes right takes 1-3 turns, so a retry with fewer left would just be cut off.
MIN_STEP_CALLS = 3

#: A script step whose reply is shorter than this share of a script of at least
#: _STUB_MIN_OLD characters is a stub or a refusal, not the file.
_STUB_MIN_OLD = 1500
_STUB_RATIO = 0.3

#: The same security finding on this many attempts in a row triggers the "make exactly this
#: edit" note.
_STALL_ATTEMPTS = 3

#: Default LLM-call budget for a whole run (``calls_budget``); ``None`` = unlimited.
DEFAULT_MAX_CALLS = 30

_AGENT_HINT = (
    "the model struggled with the agent REPL; try --mode direct, which asks for the file in "
    "a fenced code block instead (the model raised, tried to import/compile there, or "
    'never returned a value); if a step ran out of REPL turns ("No return value after N '
    'REPL iterations"), --max-turns/--repl-iterations N raises that limit'
)


#: Spec-audit passes per run (per stage in a pipeline): bounded so ``review`` cannot loop.
MAX_REVIEWS = 1


class _Run:
    """Everything one forge run holds fixed or accumulates; one instance per run."""

    def __init__(
        self,
        *,
        script_name: str,
        constraints: Constraints,
        llm: BaseLLM | None,
        mode: Mode,
        max_iterations: int,
        max_agent_turns: int | None,
        cost_budget: float | None,
        calls_budget: int | None,
        timeout: float,
        run_script: bool,
        lint: bool,
        strict_lint: bool,
        typecheck: bool,
        python: str | None,
        self_check: bool,
        on_iteration: Callable[[Iteration], None] | None,
        on_phase: Callable[[PhaseEvent], None] | None = None,
        sandbox: Literal["none", "docker"] = "none",
        sandbox_image: str | None = None,
        security_check: bool = True,
        review: bool | int = False,
        review_llm: BaseLLM | None = None,
        review_model_label: str | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if max_agent_turns is not None and max_agent_turns < 1:
            raise ValueError(
                f"max_agent_turns must be >= 1 or None (no cap), got {max_agent_turns}"
            )
        if sandbox not in ("none", "docker"):
            raise ValueError(f"sandbox must be 'none' or 'docker', got {sandbox!r}")
        if mode not in ("auto", "agent", "direct"):
            raise ValueError(f"mode must be 'auto', 'agent' or 'direct', got {mode!r}")
        if not script_name.endswith(".py") or not Path(script_name).stem.isidentifier():
            raise ValueError(
                f"script_name must be an importable module file such as 'script.py', "
                f"got {script_name!r}"
            )
        self.script_name = script_name
        self.module = Path(script_name).stem
        self.constraints = constraints
        self.llm = llm
        self.requested_mode: Mode = mode
        self.mode_now: Literal["agent", "direct"] = (
            "direct" if mode == "direct" else "agent"
        )
        self.max_iterations = max_iterations
        self.max_agent_turns = max_agent_turns
        self.cost_budget = cost_budget
        self.calls_budget = calls_budget
        self.timeout = timeout
        self.run_script = run_script
        self.lint = lint
        self.strict_lint = strict_lint
        self.typecheck = typecheck
        self.python = python
        self.sandbox = sandbox
        self.sandbox_image = sandbox_image
        self.security_check = security_check
        if not isinstance(review, bool) and (not isinstance(review, int) or review < 1):
            raise ValueError(
                "review must be False (off), True (one pass) or a whole number of passes "
                f">= 1, got {review!r}"
            )
        self.review = bool(review)
        #: A separate backend for the spec review (``None``: the main model reviews).
        self.review_llm = review_llm
        self.review_model_label = review_model_label
        self.review_meter: Meter | None = None
        #: Spec-audit passes made so far; at most ``MAX_REVIEWS`` per run.
        self.reviews_done = 0
        self.review_passes = (
            review
            if isinstance(review, int) and not isinstance(review, bool)
            else MAX_REVIEWS
        )
        #: Whether the last review that ran reported bugs and no later review cleared them.
        self.review_failed_last = False
        self.review_advisory = False
        self.review_exhausted_noted = False
        #: Whether a review call was made in the current round.
        self.review_ran = False
        #: What the review checks the script against: the spec (``improve``: the goal).
        self.review_spec = ""
        self.review_locked = ""
        #: ``BadRequestError`` steps in a row (reset by any step that got an answer).
        self.bad_requests = 0
        self.self_check = self_check
        self.on_iteration = on_iteration
        self.on_phase = on_phase
        self.iteration_now = 1
        self.repair_failures: list[str] = []
        #: The attempt a repair rolled back to when it is not the latest one (else ``None``).
        self.repair_from: int | None = None
        self.tests_name = f"test_{self.module}.py"
        self.locked: dict[str, str] = {}
        self.meter: Meter | None = None
        self.pending_hint: str | None = None
        #: Per agent step: (task kind, LLM calls it used, whether it ended without a result).
        self.step_calls: list[tuple[str, int, bool]] = []
        self.wasted_calls = 0
        self.hints: list[str] = []
        self.repl_warnings: list[str] = []
        self.replies: list[str] = []
        self.phase_times: list[tuple[str, float]] = []
        self._phase_group: str | None = None
        self._phase_start = 0.0

    # --- checks -----------------------------------------------------------------

    def mark_phase(self, label: str) -> None:
        """Time the phases of the current round for ``Iteration.phase_times``.

        Consecutive labels of one kind (``running checks`` and ``running checks (pytest)``)
        are one phase. A phase ends when the next kind starts or the round is recorded.
        """
        group = _phase_group(label)
        now = time.monotonic()
        if group != self._phase_group:
            self._close_phase(now)
            self._phase_group, self._phase_start = group, now

    def _close_phase(self, now: float) -> None:
        if self._phase_group is not None:
            self.phase_times.append((self._phase_group, now - self._phase_start))
            self._phase_group = None

    def take_phase_times(self) -> list[tuple[str, float]]:
        self._close_phase(time.monotonic())
        times, self.phase_times = self.phase_times, []
        return times

    def phase(self, label: str) -> None:
        """Tell ``on_phase`` what is happening now; a callback's own error never stops a run."""
        self.mark_phase(label)
        if self.on_phase is None:
            return
        try:
            self.on_phase(
                PhaseEvent(
                    self.iteration_now, self.max_iterations, self.mode_now, label
                )
            )
        except Exception:  # progress display must not break the run
            logger.debug("on_phase callback failed", exc_info=True)

    def check(self, candidate: Candidate) -> RunReport:
        self.phase("running checks")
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
            strict_lint=self.strict_lint,
            typecheck=self.typecheck,
            python=self.python,
            on_check=lambda name: self.phase(f"running checks ({name})"),
            sandbox=self.sandbox,
            sandbox_image=self.sandbox_image,
            security_check=self.security_check,
        )

    def _review_skip_hint(self, exc: BaseException) -> str:
        text = _error_text(exc).splitlines()[-1]
        if not self.review_model_label:
            return f"the spec review was skipped: {text}"
        hint = f"the spec review by {self.review_model_label} was skipped: {text}"
        if _REVIEW_MODEL_UNAVAILABLE.search(text):
            hint += (
                f". Check that the review model {self.review_model_label} is downloaded and "
                "loadable at --review-api-base (or --api-base); the result was kept without "
                "the review"
            )
        return hint

    def review_candidate(
        self, candidate: Candidate, *, final_round: bool
    ) -> CheckResult | None:
        """One spec-audit model call on a candidate that passed every automated check.

        Returns a failed ``review`` check carrying the bugs it found, or ``None`` when the
        reviewer said PASS, could not be understood, or could not be asked (budget, LLM
        error): a review never fails a run by itself being unavailable. On the last round
        there is no repair left, so findings are kept as an *advisory* check instead.
        """
        assert self.review_meter is not None
        self.reviews_done += 1
        self.review_ran = True
        self.phase(
            "reviewing against spec"
            + (f" ({self.review_model_label})" if self.review_model_label else "")
        )
        messages = render_review_messages(
            {
                "constraints": self.constraints,
                "script_name": self.script_name,
                "spec": self.review_spec,
                "script": candidate.script,
                "tests": candidate.tests if candidate.tests.strip() else None,
                "locked_tests": self.review_locked or None,
            }
        )
        try:
            reply = self.review_meter.direct_response(messages).content or ""
        except BudgetPoolExhaustedError as exc:
            self._hint(self._review_skip_hint(exc))
            return None
        except LLMError as exc:
            if _transient_bad_request(exc) and not (
                self.review_meter and self.review_meter.exhausted()
            ):
                try:  # one retry: the server rejected this one reply, not the request
                    reply = self.review_meter.direct_response(messages).content or ""
                except (BudgetPoolExhaustedError, LLMError) as again:
                    self._hint(self._review_skip_hint(again))
                    return None
            else:
                self._hint(self._review_skip_hint(exc))
                return None
        self.replies.append(reply)
        findings = parse_review(reply)
        if findings is None:
            self._hint(
                "the spec review reply was empty or not PASS / a bulleted list; it was ignored"
            )
            return None
        if not findings:
            self.review_failed_last = False
            return None
        self.review_failed_last = True
        n = len(findings)
        output = f"The spec review found {n} concrete problem(s):\n" + "\n".join(
            f"- {f}" for f in findings
        )
        if final_round:
            self.review_advisory = True
        return CheckResult(
            name="review", passed=final_round, output=output, advisory=final_round
        )

    def autofix(self, candidate: Candidate, *, fix_script: bool = True) -> Candidate:
        """Apply ruff's safe fixes to the candidate's own files before they are judged.

        Only what the model wrote is touched: ``candidate.script`` (unless ``fix_script`` is
        false) and ``candidate.tests`` (the generated tests, or in ``improve`` the new
        ``extra`` tests). Locked tests live in ``self.locked``, never in a candidate, and are
        never passed to ruff. No-op without ruff or with ``lint=False``.
        """
        if fix_script and self.security_check:
            narrowed, changes = narrow_chmod_masks(candidate.script)
            if changes:
                candidate = Candidate(script=narrowed, tests=candidate.tests)
                self._hint(
                    "the forge narrowed a chmod mask in the script ("
                    + ", ".join(dict.fromkeys(changes))
                    + ") so the security check (ruff S103) accepts it"
                )
        if not self.lint:
            return candidate
        files: dict[str, str] = {}
        if fix_script:
            files[self.script_name] = candidate.script
        if candidate.tests.strip():
            files[self.tests_name] = candidate.tests
        if not files:
            return candidate
        try:
            fixed = autofix_sources(files, python=self.python, timeout=self.timeout)
        except Exception:  # autofix is a nicety; it must never break a run
            logger.debug("ruff autofix failed", exc_info=True)
            return candidate
        if not fixed:
            return candidate
        return Candidate(
            script=fixed.get(self.script_name, candidate.script),
            tests=fixed.get(self.tests_name, candidate.tests),
        )

    def keep_tests_if_wiped(
        self, previous: str, new: str, *, allow_empty: bool = False
    ) -> str:
        """``new``, unless it would wipe tests that ``previous`` had: then ``previous``.

        A test-repair step sometimes returns the script, or a file with no ``test_*``
        functions, and overwriting the test file with it loses every test (pytest then exits
        5). If ``previous`` had tests and ``new`` has none, the previous file is kept. If
        ``previous`` had no tests, any replacement is allowed. ``allow_empty`` (improve mode's
        extra tests) lets the ``# no new tests`` answer through.
        """
        if not has_pytest_tests(previous) or has_pytest_tests(new):
            return new
        if allow_empty and is_empty_tests(new):
            return new
        note = (
            "a test-repair step returned a file with no test_* functions; the previous "
            "tests were kept"
        )
        if note not in self.hints:
            self.hints.append(note)
        return previous

    def _self_check_tool(self) -> Callable[[str, str], RunReport]:
        run = self

        def run_checks(script: str, tests: str) -> RunReport:
            """Run the script and its tests the way they will be judged; returns the report."""
            return run.check(Candidate(script=script, tests=tests))

        return run_checks

    # --- run-wide context -------------------------------------------------------

    def ambient(self) -> ExitStack:
        """Open the run-wide context: metered LLM override, scoped inputs, warning capture."""
        # Docker must be up before any model call: a stopped daemon fails here, not after the
        # first (paid, slow) generation.
        if self.sandbox == "docker":
            self.sandbox_image = ensure_docker_sandbox(self.sandbox_image)
        # Fail fast on a missing/invalid LLM config rather than recording it as
        # `max_iterations` failed iterations.
        inner = self.llm if self.llm is not None else get_config().llm
        self.meter = Meter(
            inner, calls_budget=self.calls_budget, cost_budget=self.cost_budget
        )
        self.review_meter = (
            Meter(self.review_llm, shared_with=self.meter)
            if self.review_llm is not None
            else self.meter
        )
        if self.requested_mode == "auto" and looks_local(inner):
            self.mode_now = "direct"
        stack = ExitStack()
        try:
            stack.enter_context(ConfigOverride(llm=self.meter))
            bound: dict[str, object] = {"constraints": self.constraints}
            if self.self_check:
                bound["run_checks"] = self._self_check_tool()
            stack.enter_context(scope(**bound))
            stack.enter_context(quiet_repl_warnings(self.repl_warnings))
        except BaseException:
            stack.close()
            raise
        return stack

    # --- one model step: returns one file's source ------------------------------

    def write(self, kind: str, **inputs: object) -> str:
        """Ask the model for one file (``kind`` names the task in ``_prompts.TASKS``)."""
        label = _STEP_LABELS.get(kind, kind)
        if kind.startswith(("repair", "fix_")) and self.repair_failures:
            where = f" in attempt #{self.repair_from}" if self.repair_from else ""
            label += " (after failed " + ", ".join(self.repair_failures) + where + ")"
        self.phase(label)
        inputs = {k: v for k, v in inputs.items() if v is not None}
        if self.mode_now == "direct":
            return self._write_direct(kind, inputs)
        return self._write_agent(kind, inputs)

    def _write_direct(self, kind: str, inputs: dict[str, object]) -> str:
        assert self.meter is not None
        messages = render_messages(
            kind,
            {
                "constraints": self.constraints,
                "script_name": self.script_name,
                **inputs,
            },
        )
        try:
            code = self._direct_step(messages)
        except RefusalError:
            if self.meter.exhausted():
                raise
            # One retry with a short, neutral clarification: local models sometimes decline a
            # benign request.
            code = self._direct_step(with_refusal_clarification(messages), retry=True)
        return "" if kind == "improve_tests" and is_empty_tests(code) else code

    def _direct_step(
        self, messages: list[dict[str, str]], *, retry: bool = False
    ) -> str:
        assert self.meter is not None
        response = self.meter.direct_response(messages)
        reply = response.content or ""
        self.replies.append(reply)
        try:
            return extract_code(reply)
        except RefusalError as exc:
            if retry:
                raise RefusalError(
                    f"{exc} (also after one retry with a clarification)"
                ) from None
            raise
        except NoCodeError:
            if response.extra.get("finish_reason") == "length":
                raise TruncatedReplyError(truncation_message(response)) from None
            raise

    def _write_agent(self, kind: str, inputs: dict[str, object]) -> str:
        assert self.meter is not None
        self._check_step_budget()
        task = _prompts.TASKS[kind] + "\n\n" + _prompts.agent_rules(kind, inputs)
        if self.self_check:
            task += "\n\n" + _prompts.SELF_CHECK
        start_calls = self.meter.calls
        try:
            try:
                out = self._invoke_agent(task, inputs, self.pending_hint)
            except (BudgetPoolExhaustedError, LLMError):
                raise
            except Exception as exc:
                # The model raised a give-up ("Unable to produce ...", "Not implemented")
                # instead of returning a file. Almost always it believes it must retype the
                # whole file: retry once, telling it to edit the file already in the REPL.
                if not is_give_up(_error_text(exc)) or not self._can_retry_step():
                    raise
                self._hint(_GIVE_UP_RETRY_HINT)
                out = self._invoke_agent(task, inputs, _prompts.COACH_GIVE_UP)
            self._reject_stub(kind, inputs, out)
        except BaseException:
            self._record_step_calls(kind, self.meter.calls - start_calls, wasted=True)
            raise
        self._record_step_calls(kind, self.meter.calls - start_calls, wasted=False)
        if "```" in out:  # the model fenced its answer anyway
            out = extract_code(out)
        if not out.strip():
            raise NoCodeError("the model returned an empty string")
        return out if kind != "improve_tests" or not is_empty_tests(out) else ""

    def _invoke_agent(
        self, task: str, inputs: dict[str, object], problem: str | None
    ) -> str:
        """One agent invoke (a step's REPL turns), inside a pool of the calls still left."""
        assert self.meter is not None
        if problem:
            inputs = {**inputs, "previous_attempt_problem": problem}
            task += (
                "\n\n`previous_attempt_problem` says why your last attempt at this step "
                "failed; avoid it."
            )
        used_before = self.meter.calls
        rc, rcost = self.meter.remaining_calls(), self.meter.remaining_cost()
        try:
            with ExitStack() as stack:
                if rc is not None or rcost is not None:
                    stack.enter_context(BudgetPool(calls_budget=rc, cost_budget=rcost))
                hooks: list[Any] = [ReplCoach()]
                if self.max_agent_turns is not None:
                    hooks.append(IterationLimit(self.max_agent_turns))
                return invoke(
                    ReturnType(str),
                    *hooks,
                    task=task,
                    script_name=self.script_name,
                    **inputs,
                )
        except BudgetPoolExhaustedError as exc:
            if rc is None or "calls budget" not in str(exc):
                raise
            raise BudgetPoolExhaustedError(
                self._budget_text(used_before, f"the {rc} left for it ran out")
            ) from exc

    def _budget_text(self, used_before: int, tail: str) -> str:
        """The one-line reason a stage ran out of LLM calls (names the budget's scope)."""
        assert self.meter is not None
        return (
            f"stage LLM-call budget of {self.meter.calls_budget} used up: {used_before} "
            f"calls were used before this step, {tail} (--max-calls is counted per stage)"
        )

    def _check_step_budget(self) -> None:
        """End the stage, with a message naming the budget, once no call is left."""
        assert self.meter is not None
        rc = self.meter.remaining_calls()
        if rc is not None and rc <= 0:
            raise BudgetPoolExhaustedError(
                self._budget_text(self.meter.calls, "none were left for a new step")
            )
        if reason := self.meter.exhausted():  # the cost budget
            raise BudgetPoolExhaustedError(reason)

    def _can_retry_step(self) -> bool:
        assert self.meter is not None
        rc = self.meter.remaining_calls()
        return rc is None or rc >= MIN_STEP_CALLS

    def _reject_stub(self, kind: str, inputs: dict[str, object], out: str) -> None:
        """Refuse a script step's reply that is a stub or an apology instead of the file.

        A model that gives up sometimes returns a few lines ("this placeholder indicates a full
        implementation is needed") rather than raising. Accepting it would replace a 500-line
        script with nothing, so the step fails and the previous attempt is kept.
        """
        old = (
            inputs.get("script")
            if kind in ("repair_script", "improve_script")
            else None
        )
        if not isinstance(old, str) or len(old) < _STUB_MIN_OLD:
            return
        if len(out.strip()) < len(old) * _STUB_RATIO or (
            len(out) < _STUB_MIN_OLD and is_give_up(out)
        ):
            raise NoCodeError(
                f"the model returned {len(out.strip())} characters for a script of "
                f"{len(old)}: a stub or a refusal, not the file; unable to use it"
            )

    def _record_step_calls(self, kind: str, calls: int, *, wasted: bool) -> None:
        self.step_calls.append((kind, calls, wasted))
        if wasted:
            self.wasted_calls += calls

    # --- failure bookkeeping ----------------------------------------------------

    def note_failure(self, exc: Exception, text: str) -> None:
        """A step died inside the model/agent (not an LLM or budget error)."""
        if self.mode_now == "direct":
            if isinstance(exc, TruncatedReplyError):
                self._hint(_TRUNCATED_HINT)
            elif isinstance(exc, RefusalError):
                self._hint(_REFUSAL_HINT)
            else:
                self._hint(
                    "the model's reply held no usable code; a larger or code-tuned model "
                    "may do better"
                )
            return
        self.pending_hint = hint_for(text) or (
            f"your last attempt ended with an error ({text.splitlines()[-1]}); this step "
            "is an edit, not a rewrite: change the file already bound in the REPL with "
            ".replace(old, new, 1), check the result changed, and return it"
        )
        self._hint(_AGENT_HINT)
        if self.requested_mode == "auto":
            self.mode_now = "direct"
            self._hint("auto mode switched to direct mode for the rest of the run")

    def _hint(self, text: str) -> None:
        if text not in self.hints:
            self.hints.append(text)


def has_pytest_tests(source: str) -> bool:
    """Whether ``source`` parses and defines at least one test pytest would collect.

    That is a top-level ``def test_...`` / ``async def test_...``, or a top-level
    ``class Test...`` with such a method. Unparsable source counts as having none.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False

    def is_test(node: ast.stmt) -> bool:
        return isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef
        ) and node.name.startswith("test")

    for node in tree.body:
        if is_test(node):
            return True
        if (
            isinstance(node, ast.ClassDef)
            and node.name.startswith("Test")
            and any(is_test(m) for m in node.body)
        ):
            return True
    return False


def _phase_group(label: str) -> str:
    """The short name of the phase a label belongs to: ``script``, ``tests`` or ``checks``."""
    if label.startswith("running checks"):
        return "checks"
    if label.startswith("reviewing"):
        return "review"
    base = label.split(" (")[0]
    if "script" in base or base.startswith("improv"):
        return "script"
    return "tests"


_STEP_LABELS = {
    "write_script": "generating script",
    "write_tests": "generating tests",
    "repair_script": "repairing script",
    "repair_tests": "repairing tests",
    "improve_script": "improving script",
    "improve_tests": "writing new tests",
    "characterize": "writing characterization tests",
    "fix_characterization": "repairing characterization tests",
}


def write_script(
    spec: str, *, constraints: Constraints | None = None, script_name: str = "script.py"
) -> str:
    """One agent invoke: a complete script for ``spec``, as source text (no checks run).

    Uses whatever LLM is configured (``jaz.configure`` / ``jaz.ConfigOverride``).
    """
    task = _prompts.TASKS["write_script"] + "\n\n" + _prompts.AGENT_RULES
    with scope(constraints=constraints or Constraints()):
        return invoke(
            ReturnType(str), ReplCoach(), task=task, spec=spec, script_name=script_name
        )


def write_tests(spec: str, script: str, *, script_name: str = "script.py") -> str:
    """One agent invoke: a pytest module for ``script`` (which implements ``spec``)."""
    task = _prompts.TASKS["write_tests"] + "\n\n" + _prompts.AGENT_RULES
    return invoke(
        ReturnType(str),
        ReplCoach(),
        task=task,
        spec=spec,
        script=script,
        script_name=script_name,
    )


def _record(
    run: _Run,
    history: list[Iteration],
    phase: Phase,
    start: float,
    mode: str,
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
        mode=mode,
        replies=run.replies,
    )
    run.replies = []
    if run.review_ran and run.review_model_label:
        it.review_model = run.review_model_label
    run.review_ran = False
    it.phase_times = run.take_phase_times()
    history.append(it)
    if run.on_iteration is not None:
        run.on_iteration(it)
    return it


def _error_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def _finish(
    run: _Run,
    history: list[Iteration],
    status: str,
    error: str | None = None,
    generated_locked: dict[str, str] | None = None,
) -> ForgeResult:
    passed = [it for it in history if it.passed and it.phase != "baseline"]
    produced = [
        it for it in history if it.candidate is not None and it.phase != "baseline"
    ]
    best = None
    if passed:
        candidate = passed[-1].candidate
    elif produced:
        best = _best(produced)
        candidate = best.candidate if best is not None else produced[-1].candidate
    else:
        candidate = None
    meter = run.meter
    if status == "budget_exhausted" and meter is not None:
        run._hint(_budget_hint(meter.calls_budget, run.max_agent_turns))
    return ForgeResult(
        status=status,  # type: ignore[arg-type]
        iterations=history,
        candidate=candidate,
        script_name=run.script_name,
        tests_name=run.tests_name,
        error=error,
        generated_locked_tests=generated_locked or {},
        hints=list(run.hints),
        repl_warnings=list(run.repl_warnings),
        best_index=best.index if best is not None else None,
        calls_used=meter.calls if meter is not None else None,
        calls_budget=meter.calls_budget if meter is not None else None,
        calls_wasted=run.wasted_calls,
    )


def _budget_hint(budget: int | None, turns: int | None) -> str:
    per = turns or 10
    return (
        f"--max-calls ({budget}) is the LLM-call budget of ONE stage (each pipeline stage gets "
        f"its own) and every REPL turn of every agent step uses one call: a stuck step can use "
        f"{per} calls, so that budget covers only about {(budget or 0) // per} such steps "
        "however high --max-iterations is. Raise --max-calls (rule of thumb: iterations x 2 "
        "steps x --repl-iterations, plus the review calls) or lower --repl-iterations"
    )


#: How many ``BadRequestError`` (HTTP 400) steps in a row are tolerated as transient before
#: the run stops with ``llm_error``.
MAX_BAD_REQUESTS = 2

#: A review-model error saying the model itself is missing or could not be loaded.
_REVIEW_MODEL_UNAVAILABLE = re.compile(
    r"(?:invalid|unknown|unsupported|no such) model|model .{0,80}(?:not found|does not exist|"
    r"not loaded|is not supported|could not be loaded|failed to load)|not found",
    re.IGNORECASE,
)

_PERMANENT_400 = re.compile(
    r"context (?:length|window|size)|maximum context|too many tokens|exceeds? .{0,40}context|"
    r"n_ctx|prompt is too long|input is too long|"
    r"(?:invalid|unknown|unsupported|no such) model|model .{0,60}(?:not found|does not exist|"
    r"not loaded|is not supported)|invalid[_ ]api[_ ]key|incorrect api key|"
    r"unsupported (?:parameter|value)|invalid[_ ]request_error.{0,80}parameter",
    re.IGNORECASE,
)


def _permanent_bad_request(exc: BaseException) -> bool:
    """Whether a ``BadRequestError`` is one that resending cannot fix: the input is too long
    for the context, the model is wrong or missing, the key is bad, a parameter is invalid, or
    the content was blocked. Everything else (a bare ``Error code: 400``, a server that could
    not parse the model's reply) is treated as transient."""
    if isinstance(exc, ContextWindowExceededError | ContentPolicyViolationError):
        return True
    return _PERMANENT_400.search(str(exc)) is not None


def _transient_bad_request(exc: BaseException) -> bool:
    return isinstance(exc, BadRequestError) and not _permanent_bad_request(exc)


def _step(
    run: _Run, history: list[Iteration], phase: Phase, produce: Callable[[], Candidate]
) -> tuple[Iteration | None, str | None]:
    """Run one model step plus checks. Returns (iteration, stop status or None)."""
    start = time.monotonic()
    mode = run.mode_now
    run.iteration_now = len(history) + 1
    try:
        candidate = produce()
    except BudgetPoolExhaustedError as exc:
        _record(run, history, phase, start, mode, None, None, _error_text(exc))
        return None, "budget_exhausted"
    except BadRequestError as exc:
        text = _error_text(exc)
        run.bad_requests += 1
        if _permanent_bad_request(exc) or run.bad_requests > MAX_BAD_REQUESTS:
            if not _permanent_bad_request(exc):
                text += (
                    f"\n({run.bad_requests} rejected requests (HTTP 400) in a row; "
                    "giving up)"
                )
            _record(run, history, phase, start, mode, None, None, text)
            return None, "llm_error"
        # A transient rejection, such as a local server failing to parse one reply: this
        # iteration is lost, the run goes on.
        text += (
            f"\n(rejected request {run.bad_requests} of {MAX_BAD_REQUESTS} in a row; "
            "continuing with the next iteration)"
        )
        return _record(run, history, phase, start, mode, None, None, text), None
    except LLMError as exc:
        _record(run, history, phase, start, mode, None, None, _error_text(exc))
        return None, "llm_error"
    except Exception as exc:  # noqa: BLE001 - any agent-side failure is one failed iteration
        # The agent raised, ran out of turns, never returned the right type, or the reply held
        # no code: a failed iteration, not a failed run. Configuration errors cannot land
        # here: `ambient()` checks the config before the first step.
        text = _error_text(exc)
        run.note_failure(exc, text)
        run.bad_requests = 0
        return _record(run, history, phase, start, mode, None, None, text), None
    run.pending_hint = None
    run.bad_requests = 0
    # The baseline's script is the user's original: only the tests written for it are tidied.
    candidate = run.autofix(candidate, fix_script=phase != "baseline")
    report = run.check(candidate)
    if (
        run.review
        and report.passed
        and phase != "baseline"
        and run.reviews_done < run.review_passes
    ):
        # A pass that found bugs sends the candidate back for repair; once the automated
        # checks pass again, the next pass reviews that new version, until a review says
        # PASS or the passes are used up.
        found = run.review_candidate(
            candidate, final_round=run.iteration_now >= run.max_iterations
        )
        if found is not None:
            report.checks.append(found)
    elif (
        run.review
        and report.passed
        and phase != "baseline"
        and run.review_failed_last
        and not run.review_advisory
        and not run.review_exhausted_noted
    ):
        # The passes are used up and the last review had found bugs: this version was not
        # reviewed again. Say so instead of passing silently.
        run.review_exhausted_noted = True
        run._hint(
            f"the {run.review_passes} review pass(es) were used up and the last review "
            "found bugs; the final version passed the automated checks but was not "
            "reviewed again (raise the --review count to review it)"
        )
    return _record(run, history, phase, start, mode, candidate, report), None


def _best(history: list[Iteration]) -> Iteration | None:
    """The checked candidate with the lowest ``RunReport.score``; ties go to the latest.

    Repairs start from this one, not from the latest: a round that regressed (say, to a
    syntax error) is dropped instead of being built on.
    """
    best: Iteration | None = None
    for it in history:
        if it.candidate is None or it.report is None:
            continue
        if best is None or it.report.score <= best.report.score:  # type: ignore[union-attr]
            best = it
    return best


_FINDING = re.compile(
    r"^[^\s:]+:(?P<line>\d+)(?::\d+)?:\s*(?P<code>[A-Z]+\d+)\s+(?P<msg>.*)$",
    re.MULTILINE,
)


def _security_findings(report: RunReport | None) -> list[tuple[int, str, str]]:
    """The ruff `S` findings of a failed security check as `(line, code, message)`."""
    if report is None:
        return []
    out: list[tuple[int, str, str]] = []
    for c in report.failed:
        if c.name == "security":
            out.extend(
                (int(m["line"]), m["code"], m["msg"].strip())
                for m in _FINDING.finditer(c.output)
            )
    return out


def _security_signature(report: RunReport | None) -> frozenset[tuple[str, str]]:
    return frozenset(
        (code, re.sub(r"\d+", "N", msg)) for _, code, msg in _security_findings(report)
    )


def _focus_note(history: list[Iteration], prev: Iteration) -> str | None:
    """A targeted note for a repair whose only blocker is a lint-style security finding.

    Names the flagged source line and its fix, tells the model to change nothing else when the
    tests already pass, and, when the same finding has survived three attempts in a row,
    says so: retyping the file around it evidently does not remove it.
    """
    candidate, report = prev.candidate, prev.report
    findings = _security_findings(report)
    if candidate is None or report is None or not findings:
        return None
    lines = candidate.script.splitlines()
    shown = []
    for number, code, msg in findings[:5]:
        text = lines[number - 1].strip() if 0 < number <= len(lines) else "?"
        fix = SECURITY_FIXES.get(code, "see the secure-coding rules")
        shown.append(f"  line {number}: {text}  ->  {code} {msg}. Fix: {fix}")
    parts = []
    if [c.name for c in report.failed] == ["security"]:
        parts.append(
            "Only the security check failed; the tests all pass. Change ONLY the flagged "
            "line(s) below and leave everything else exactly as it is."
        )
    seen = [it for it in history if it.candidate is not None and it.report is not None]
    sig = _security_signature(report)
    run_length = 0
    for it in reversed(seen):
        if _security_signature(it.report) != sig:
            break
        run_length += 1
    if run_length >= _STALL_ATTEMPTS:
        parts.append(
            f"The same security finding has survived the last {run_length} attempts: "
            "rewriting the file around it did not remove it. Make exactly the edit below "
            "with `script.replace(...)` and change nothing else."
        )
    parts.append("Flagged:\n" + "\n".join(shown))
    return "\n".join(parts)


def _script_note(history: list[Iteration], prev: Iteration) -> str | None:
    """The `note` of a script repair: the regression note and the targeted security note."""
    notes = [_regression_note(history, prev), _focus_note(history, prev)]
    joined = "\n\n".join(n for n in notes if n)
    return joined or None


def _regression_note(history: list[Iteration], base: Iteration) -> str | None:
    """Tell the model when it is repairing an earlier attempt, not the latest one."""
    latest = next((it for it in reversed(history) if it.candidate and it.report), None)
    if latest is None or latest is base:
        return None
    return (
        f"Attempt #{latest.index} made things worse ({latest.report.score} vs "  # type: ignore[union-attr]
        f"{base.report.score}; its failures: "  # type: ignore[union-attr]
        + ", ".join(c.name for c in latest.report.failed)  # type: ignore[union-attr]
        + f") and was discarded. You are fixing attempt #{base.index}, shown here."
    )


def _output_mentions(output: str, name: str) -> bool:
    """Whether a tool's output has a finding located in file ``name`` (``name:line...``)."""
    return any(line.lstrip().startswith(f"{name}:") for line in output.splitlines())


_SECTION = re.compile(r"^_{2,} .+? _{2,}$", re.MULTILINE)
_FRAME = re.compile(r"^(\S+?\.py):\d+: ", re.MULTILINE)
_CAPTURED = re.compile(r"^-{3,} Captured ", re.MULTILINE)
_SUMMARY_START = re.compile(r"^=+ short test summary info", re.MULTILINE)
_ASSERTION_E = re.compile(r"^E\s+(assert\b|AssertionError\b|Failed:)", re.MULTILINE)


def _pytest_blame(
    output: str, script_name: str, editable: str, locked: Collection[str]
) -> list[str]:
    """Where each failure in a ``pytest --tb=short`` report was raised, one word per failure.

    The deepest frame in a project file decides: ``"script"`` (the exception came from inside
    the script), ``"locked"`` (a locked test file: not ours to edit), ``"test-lib"`` (the
    editable tests called a library that raised, e.g. ``Path.mkdir`` -> ``FileExistsError``: a
    mistake in the test itself), ``"test"`` (raised in the editable tests: an assertion or a
    wrong call, the script may be wrong instead) or ``"unknown"`` (no frame to go by).
    """
    body = _SUMMARY_START.split(output, maxsplit=1)[0]
    parts = _SECTION.split(body)
    kinds: list[str] = []
    for part in parts[1:]:  # parts[0] is what precedes the first failure header
        captured = _CAPTURED.search(part)
        text = part[: captured.start()] if captured else part
        frames = [re.split(r"[\\/]", m.group(1))[-1] for m in _FRAME.finditer(text)]
        known = {script_name, editable, *locked}
        last = max((i for i, f in enumerate(frames) if f in known), default=None)
        if last is None:
            kinds.append("unknown")
        elif frames[last] == script_name:
            kinds.append("script")
        elif frames[last] != editable:
            kinds.append("locked")
        elif last < len(frames) - 1 and not _ASSERTION_E.search(text):
            kinds.append("test-lib")
        else:
            kinds.append("test")
    return kinds


def _tests_suspect(
    report: RunReport | None,
    tests_name: str,
    script_name: str | None = None,
    locked: Collection[str] = (),
    *,
    force: bool = False,
) -> bool:
    """Whether the (editable) tests may be at fault, so the model should look at them before
    the script.

    True when the syntax check hit the tests file, when ruff or mypy fail with findings located
    in the tests file, or when pytest failed in a way that points at them: a collection or
    fixture error, an assertion or exception raised in the tests file, or a failure with no
    traceback to go by (including no tests collected, exit code 5). Not when every pytest
    failure was raised inside the script (``NameError`` in ``script.py``...) or in a locked test
    file, nor for smoke/import failures. ``force`` (the same pytest failure twice running)
    makes any pytest failure suspect: changing the script did not help. Without
    ``script_name`` every pytest failure counts, as before.
    """
    if report is None:
        return False
    for c in report.failed:
        if c.name == "pytest":
            if force or script_name is None:
                return True
            kinds = _pytest_blame(c.output, script_name, tests_name, locked)
            if not kinds or any(k in ("test", "test-lib", "unknown") for k in kinds):
                return True
        elif c.name == "review":
            return True  # the tests may codify the bug the review found
        elif c.name in ("syntax", "ruff", "mypy") and _output_mentions(
            c.output, tests_name
        ):
            return True
    return False


def _tests_at_fault(
    report: RunReport | None, tests_name: str, script_name: str, locked: Collection[str]
) -> bool:
    """Whether every failure is plainly a mistake in the editable tests, so the script (which
    passed everything else) should be left alone: ruff/mypy/syntax findings only in the tests
    file, or pytest failures all raised by a library call made directly in the tests
    (``FileExistsError`` from ``Path.mkdir``...). Assertions are not included: they could just
    as well be the script's fault."""
    if report is None or not report.failed:
        return False
    for c in report.failed:
        if c.name == "pytest":
            kinds = _pytest_blame(c.output, script_name, tests_name, locked)
            if not kinds or any(k != "test-lib" for k in kinds):
                return False
        elif c.name in ("syntax", "ruff", "mypy"):
            lines = [
                ln.strip()
                for ln in c.output.splitlines()
                if re.match(r"^\S+?:\d+:", ln.strip())
            ]
            if not lines or any(not ln.startswith(f"{tests_name}:") for ln in lines):
                return False
        else:
            return False
    return True


def _latest(history: list[Iteration]) -> Iteration | None:
    return next(
        (it for it in reversed(history) if it.candidate and it.report is not None),
        None,
    )


def _base(
    history: list[Iteration], tests_name: str, script_name: str, locked: Collection[str]
) -> Iteration | None:
    """The attempt to repair from: the best-scoring one, except when the latest attempt's
    script is sound and only its own tests are wrong.

    Scores rank a plain test mistake (pytest fails) below a script that merely has a mypy or
    ruff finding, so repairing from the best attempt would throw the sound script away and
    never see the test mistake, which only the latest report shows. Then the latest attempt is
    the base.
    """
    best = _best(history)
    latest = _latest(history)
    if best is None or latest is None or latest is best:
        return best
    if _tests_at_fault(latest.report, tests_name, script_name, locked):
        return latest
    return best


def _only_tests_lint(report: RunReport | None, tests_name: str) -> bool:
    """Whether every failure is a ruff/mypy finding in the tests file alone.

    Then the script is fine as it is; rewriting it could only break something.
    """
    if report is None or not report.failed:
        return False
    for c in report.failed:
        if c.name not in ("ruff", "mypy"):
            return False
        lines = [
            ln for ln in c.output.splitlines() if re.match(r"^\S+?:\d+:", ln.strip())
        ]
        if not lines or any(
            not ln.strip().startswith(f"{tests_name}:") for ln in lines
        ):
            return False
    return True


_SUMMARY_LINE = re.compile(r"^(FAILED|ERROR) (\S+)", re.MULTILINE)


def _pytest_signature(report: RunReport | None) -> frozenset[str]:
    """What pytest failed on, for spotting the same failure twice: the failing test node ids
    (``FAILED path::test - message`` lines of the short summary), else the output's last
    lines with digits blanked. Empty if pytest passed or did not run."""
    if report is None:
        return frozenset()
    for c in report.failed:
        if c.name != "pytest" or c.skipped:
            continue
        ids = {m.group(2) for m in _SUMMARY_LINE.finditer(c.output)}
        if ids:
            return frozenset(ids)
        tail = [ln for ln in c.output.strip().splitlines() if ln.strip()][-3:]
        return frozenset({re.sub(r"\d+", "N", " ".join(tail))}) if tail else frozenset()
    return frozenset()


def _repeat_note(history: list[Iteration]) -> str | None:
    """A note for the test-repair step when the last two rounds failed pytest the same way.

    Fixing the script twice did not help, so the tests (or what they assume about the
    platform: paths, line endings, the working directory) are the likely culprit.
    """
    seen = [it for it in history if it.candidate is not None and it.report is not None]
    if len(seen) < 2:
        return None
    sig = _pytest_signature(seen[-1].report)
    if not sig or sig != _pytest_signature(seen[-2].report):
        return None
    return (
        f"Attempts #{seen[-2].index} and #{seen[-1].index} failed pytest in exactly the same "
        "way, so changing the script did not help: the tests themselves are probably wrong. "
        "Look for hardcoded Unix paths, files outside `tmp_path`, wrong expected values or "
        "assumptions the spec does not make, and fix the tests."
    )


_TRUNCATED_HINT = (
    'the model\'s reply was cut off by the output token limit (finish_reason="length"): '
    "raise --max-tokens (default 10000), or use --reasoning-effort low so fewer tokens go "
    "to reasoning"
)


_GIVE_UP_RETRY_HINT = (
    'a model step gave up (it raised "Unable to produce ..." / "Not implemented" or '
    "apologised); it was retried once with a nudge to edit the file already bound in the "
    "REPL instead of retyping it"
)

_REFUSAL_HINT = (
    "the model refused the request (a refusal reply, not code, so nothing was taken from it); "
    "try --reasoning-effort low or a different model, or rephrase the spec in neutral terms"
)


_COMMON_DOC = """
    Args:
        constraints: Python version, allowed dependencies, smoke-run arguments, notes.
        script_name: File name of the script; its stem is the module tests import.
        llm: Backend to use for this run; default is the globally configured one.
        mode: ``"agent"`` drives each step as a JAZ invoke, ``"direct"`` as one plain chat
            completion with the file in a fenced block (for small/local models), ``"auto"``
            (default) picks ``direct`` for local-looking backends (custom ``api_base``,
            ``ollama/``, ``lm_studio/``, ``hosted_vllm/``) and ``agent`` otherwise, and
            falls back to ``direct`` if the agent REPL fails a step.
        max_iterations: Total iterations, the first included.
        max_agent_turns: Per-step cap on agent turns (agent mode); ``None`` = no cap.
        cost_budget: USD ceiling for the whole run (needs a backend that reports cost).
        calls_budget: LLM-call ceiling for the whole run, both modes (default 30; ``None`` =
            unlimited).
        timeout: Seconds per subprocess (smoke run, pytest, ruff, mypy).
        run_script: Whether to smoke-run the script.
        lint: Run ruff when it is installed; its findings are *advisory* (reported to the
            model, not failures) except real errors (``E9,F63,F7,F82``). ``strict_lint``: any
            finding fails the check. ``typecheck``: run mypy when installed.
        python: Interpreter for the checks (needs pytest); default this one.
        self_check: Agent mode: give the agent a ``run_checks(script, tests)`` tool.
        on_iteration: Called with each :class:`Iteration` as it is recorded.
        on_phase: Called with a :class:`PhaseEvent` whenever the run moves to a new step
            (writing the script, writing tests, repairing, running a check), for live
            progress display.
        sandbox: ``"none"`` (the library default, unchanged) runs the smoke run and pytest as
            subprocesses of this Python; ``"docker"`` runs them in a hardened ``--network=none``
            container. The ``jaz-forge`` command line defaults to ``"docker"``. With
            ``"docker"``, Docker is checked **before the first model call** and
            :class:`jaz.forge.SandboxError` is raised if it is missing or stopped.
        sandbox_image: Image for ``sandbox="docker"`` (default ``jaz-forge-sandbox:py312``,
            built on first use).
        security_check: Run the ``security`` check (ruff's ``S``/bandit rules) on the script,
            on by default; findings fail the round and are fed back for repair.
        review: Opt-in spec audit (default off, zero extra calls). When a round passes every
            automated check, one more model call reads the spec (``improve``: the goal), the
            script and the tests and lists concrete semantic bugs (kept files deleted, a
            dry-run that still changes files, ...) or says ``PASS``. Findings become a failed
            ``review`` check, and the next round repairs both the tests (which may codify the
            bug) and the script. At most one review per run; on the last round the findings
            are advisory (the run still passes).
        review: Opt-in spec-audit passes: ``False`` (default) is off, ``True`` is one pass, and
            a whole number ``N >= 1`` is up to ``N`` passes. A pass that finds bugs sends the
            candidate back for repair, and the next pass reviews the repaired version once the
            automated checks pass again, until a review says ``PASS`` or the passes are used
            up. When they are used up and the last review found bugs, the run still passes on
            the automated checks, with a hint saying the final version was not reviewed again.
"""


def generate(
    spec: str,
    *,
    constraints: Constraints | None = None,
    script_name: str = "script.py",
    llm: BaseLLM | None = None,
    mode: Mode = "auto",
    max_iterations: int = 10,
    max_agent_turns: int | None = DEFAULT_MAX_AGENT_TURNS,
    cost_budget: float | None = None,
    calls_budget: int | None = DEFAULT_MAX_CALLS,
    timeout: float = 60.0,
    run_script: bool = True,
    lint: bool = True,
    strict_lint: bool = False,
    typecheck: bool = False,
    python: str | None = None,
    self_check: bool = False,
    on_iteration: Callable[[Iteration], None] | None = None,
    on_phase: Callable[[PhaseEvent], None] | None = None,
    sandbox: Literal["none", "docker"] = "none",
    sandbox_image: str | None = None,
    security_check: bool = True,
    review: bool | int = False,
    review_llm: BaseLLM | None = None,
    review_model_label: str | None = None,
) -> ForgeResult:
    """Generate a script and its pytest tests from ``spec``, then repair until green.

    Iteration 1 writes the script and, in a separate model step, its tests (which sees the
    spec and the script). Each later iteration hands the model the previous script, tests
    and :class:`RunReport`: it may correct the tests (only when pytest failed) and then the
    script. The loop stops when every check passes, after ``max_iterations`` iterations, or
    when the call/cost budget runs out.

    The candidate's code runs on this machine in a subprocess with a timeout — not a
    sandbox. See :mod:`jaz.forge`.
    __COMMON__
    Returns:
        A :class:`ForgeResult` with every iteration's candidate and report.
    """
    run = _Run(
        script_name=script_name,
        constraints=constraints or Constraints(),
        llm=llm,
        mode=mode,
        max_iterations=max_iterations,
        max_agent_turns=max_agent_turns,
        cost_budget=cost_budget,
        calls_budget=calls_budget,
        timeout=timeout,
        run_script=run_script,
        lint=lint,
        strict_lint=strict_lint,
        typecheck=typecheck,
        python=python,
        self_check=self_check,
        on_iteration=on_iteration,
        on_phase=on_phase,
        sandbox=sandbox,
        sandbox_image=sandbox_image,
        security_check=security_check,
        review=review,
        review_llm=review_llm,
        review_model_label=review_model_label,
    )
    run.review_spec = spec
    history: list[Iteration] = []

    def first() -> Candidate:
        script = run.write("write_script", spec=spec)
        tests = run.write("write_tests", spec=spec, script=script)
        return Candidate(script=script, tests=tests)

    def repair(prev: Iteration) -> Callable[[], Candidate]:
        def go() -> Candidate:
            c, report = prev.candidate, prev.report
            run.repair_failures = [c.name for c in report.failed] if report else []
            assert c is not None
            latest = _latest(history)
            run.repair_from = prev.index if latest is not prev else None
            repeated = _repeat_note(history) is not None
            tests = c.tests
            if (
                _tests_suspect(
                    report, run.tests_name, run.script_name, run.locked, force=repeated
                )
                or not tests.strip()
            ):
                tests = run.keep_tests_if_wiped(
                    c.tests,
                    run.write(
                        "repair_tests",
                        spec=spec,
                        script=c.script,
                        tests=c.tests,
                        report=report,
                        note=_repeat_note(history),
                    ),
                )
            if _only_tests_lint(report, run.tests_name) or (
                not repeated
                and _tests_at_fault(report, run.tests_name, run.script_name, run.locked)
            ):
                # Only the tests are wrong: the script passed, leave it alone.
                return Candidate(script=c.script, tests=tests)
            script = run.write(
                "repair_script",
                spec=spec,
                script=c.script,
                tests=tests,
                report=report,
                note=_script_note(history, prev),
            )
            return Candidate(script=script, tests=tests)

        return go

    with run.ambient():
        while len(history) < run.max_iterations:
            prev = _base(history, run.tests_name, run.script_name, run.locked)
            it, stop = _step(
                run,
                history,
                "generate" if prev is None else "repair",
                first if prev is None else repair(prev),
            )
            if stop:
                return _finish(run, history, stop, history[-1].error)
            if it is not None and it.passed:
                return _finish(run, history, "passed")
    return _finish(run, history, "max_iterations")


def _locked_text(files: Mapping[str, str]) -> str:
    """What the model is shown as ``locked_tests``: the source itself for one file, else every
    file under a ``# ===== name =====`` header."""
    if len(files) == 1:
        return next(iter(files.values()))
    return "\n\n".join(f"# ===== {name} =====\n{src}" for name, src in files.items())


def improve(
    script: str,
    tests: str | Mapping[str, str] | None = None,
    *,
    goal: str = "Refactor for clarity, robustness and maintainability without changing behavior.",
    constraints: Constraints | None = None,
    script_name: str = "script.py",
    tests_name: str | None = None,
    extra_tests_name: str | None = None,
    llm: BaseLLM | None = None,
    mode: Mode = "auto",
    max_iterations: int = 10,
    max_agent_turns: int | None = DEFAULT_MAX_AGENT_TURNS,
    cost_budget: float | None = None,
    calls_budget: int | None = DEFAULT_MAX_CALLS,
    timeout: float = 60.0,
    run_script: bool = True,
    lint: bool = True,
    strict_lint: bool = False,
    typecheck: bool = False,
    python: str | None = None,
    self_check: bool = False,
    on_iteration: Callable[[Iteration], None] | None = None,
    on_phase: Callable[[PhaseEvent], None] | None = None,
    sandbox: Literal["none", "docker"] = "none",
    sandbox_image: str | None = None,
    security_check: bool = True,
    review: bool | int = False,
    review_llm: BaseLLM | None = None,
    review_model_label: str | None = None,
) -> ForgeResult:
    """Improve an existing script toward ``goal`` while its tests stay green.

    ``tests`` (your existing pytest module, saved as ``tests_name``, default
    ``test_<stem>.py``) is **locked**: every candidate is run against it unchanged, and the
    model cannot edit it. ``tests`` may also be a mapping ``{file name: source}`` to lock
    several test files at once (``tests_name`` is then unused); every file is run, and the
    model is shown all of them. New tests the model writes for what ``goal`` adds go in a
    separate module, ``test_<stem>_extra.py`` (or ``extra_tests_name``, which must not be one
    of the locked file names). Without ``tests``, the run first writes
    characterization tests that pin the script's current behavior ("baseline" iterations,
    repaired until they pass against the original), then locks those.

    ``result.files()`` lists what to write back: the improved script, the extra tests, and
    generated locked tests if any.
    __COMMON__
    """
    module = Path(script_name).stem
    run = _Run(
        script_name=script_name,
        constraints=constraints or Constraints(),
        llm=llm,
        mode=mode,
        max_iterations=max_iterations,
        max_agent_turns=max_agent_turns,
        cost_budget=cost_budget,
        calls_budget=calls_budget,
        timeout=timeout,
        run_script=run_script,
        lint=lint,
        strict_lint=strict_lint,
        typecheck=typecheck,
        python=python,
        self_check=self_check,
        on_iteration=on_iteration,
        on_phase=on_phase,
        sandbox=sandbox,
        sandbox_image=sandbox_image,
        security_check=security_check,
        review=review,
        review_llm=review_llm,
        review_model_label=review_model_label,
    )
    locked_name = tests_name or f"test_{module}.py"
    extra_name = extra_tests_name or f"test_{module}_extra.py"
    locked_files: dict[str, str] | None
    if isinstance(tests, Mapping):
        locked_files = dict(tests) or None
    else:
        locked_files = None if tests is None else {locked_name: tests}
    if locked_files is not None and extra_name in locked_files:
        raise ValueError(
            f"the new-tests file {extra_name!r} would collide with a locked test file; "
            "pass a different extra_tests_name"
        )
    locked_text = _locked_text(locked_files) if locked_files is not None else ""
    history: list[Iteration] = []
    generated_locked: dict[str, str] = {}
    run.review_spec = goal
    run.review_locked = locked_text

    with run.ambient():
        if locked_files is None:
            # Baseline: the original script is fixed; only the tests may change. While
            # building them, they are the candidate's own tests (nothing is locked yet).
            run.tests_name = locked_name

            def characterize() -> Candidate:
                return Candidate(
                    script=script, tests=run.write("characterize", script=script)
                )

            def fix_tests(prev: Iteration) -> Callable[[], Candidate]:
                def go() -> Candidate:
                    assert prev.candidate is not None
                    run.repair_failures = (
                        [c.name for c in prev.report.failed] if prev.report else []
                    )
                    fixed = run.keep_tests_if_wiped(
                        prev.candidate.tests,
                        run.write(
                            "fix_characterization",
                            script=script,
                            tests=prev.candidate.tests,
                            report=prev.report,
                        ),
                    )
                    return Candidate(script=script, tests=fixed)

                return go

            while True:
                if len(history) >= run.max_iterations:
                    return _finish(
                        run,
                        history,
                        "max_iterations",
                        "could not write passing characterization tests",
                    )
                prev = _best(history)
                it, stop = _step(
                    run,
                    history,
                    "baseline",
                    characterize if prev is None else fix_tests(prev),
                )
                if stop:
                    return _finish(run, history, stop, history[-1].error)
                if it is not None and it.passed:
                    assert it.candidate is not None
                    locked_files = {locked_name: it.candidate.tests}
                    locked_text = it.candidate.tests
                    run.review_locked = locked_text
                    generated_locked = dict(locked_files)
                    break

        assert locked_files is not None
        run.tests_name = extra_name
        run.locked = dict(locked_files)
        improve_start = len(history)

        def first() -> Candidate:
            new = run.write(
                "improve_script", goal=goal, script=script, locked_tests=locked_text
            )
            extra = run.write(
                "improve_tests", goal=goal, script=new, locked_tests=locked_text
            )
            return Candidate(script=new, tests=extra)

        def repair(prev: Iteration) -> Callable[[], Candidate]:
            def go() -> Candidate:
                c, report = prev.candidate, prev.report
                run.repair_failures = [c.name for c in report.failed] if report else []
                assert c is not None
                latest = _latest(history[improve_start:])
                run.repair_from = prev.index if latest is not prev else None
                repeated = _repeat_note(history) is not None
                extra = c.tests
                if _tests_suspect(
                    report, run.tests_name, run.script_name, run.locked, force=repeated
                ):
                    extra = run.keep_tests_if_wiped(
                        c.tests,
                        run.write(
                            "improve_tests",
                            goal=goal,
                            script=c.script,
                            locked_tests=locked_text,
                            extra_tests=c.tests or None,
                            report=report,
                            note=_repeat_note(history),
                        ),
                        allow_empty=True,
                    )
                if _only_tests_lint(report, run.tests_name) or (
                    not repeated
                    and _tests_at_fault(
                        report, run.tests_name, run.script_name, run.locked
                    )
                ):
                    return Candidate(script=c.script, tests=extra)
                new = run.write(
                    "improve_script",
                    goal=goal,
                    script=c.script,
                    locked_tests=locked_text,
                    extra_tests=extra or None,
                    report=report,
                    note=_script_note(history, prev),
                )
                return Candidate(script=new, tests=extra)

            return go

        while len(history) < run.max_iterations:
            prev = _base(
                history[improve_start:], run.tests_name, run.script_name, run.locked
            )
            it, stop = _step(
                run,
                history,
                "improve" if prev is None else "repair",
                first if prev is None else repair(prev),
            )
            if stop:
                return _finish(run, history, stop, history[-1].error, generated_locked)
            if it is not None and it.passed:
                return _finish(
                    run, history, "passed", generated_locked=generated_locked
                )
    return _finish(run, history, "max_iterations", generated_locked=generated_locked)


for _fn in (generate, improve):
    _fn.__doc__ = (_fn.__doc__ or "").replace("__COMMON__", _COMMON_DOC)
