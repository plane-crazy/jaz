"""Turn the REPL's raw errors into concrete corrective instructions for the model.

Small models, shown ``ImportError: Import of module 're' is forbidden in the REPL``, tend to
retry the same thing or give up with ``raise``. :class:`ReplCoach` appends a one-line
instruction to such a turn's feedback, and turns a bare ``raise`` into a recoverable turn
(a limited number of times) so the model gets a chance to simply ``return`` its source.
:func:`hint_for` does the same for an error that ended a whole step, so the next attempt's
prompt can say what went wrong.
"""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..exceptions import JazException
from ..hooks import Hook
from ..hooks.effects import Effect, ModifyExecResult
from ..hooks.events import REPLExecComplete
from ..repl._types import Continue, Raise
from . import _prompts

if TYPE_CHECKING:
    from collections.abc import Iterator

_IMPORT = re.compile(
    r"forbidden in the REPL|Cannot import|ImportError|ModuleNotFoundError",
    re.IGNORECASE,
)
_BUILTIN = re.compile(
    r"name '(compile|exec|eval|open|subprocess|__import__|globals|locals)' is not defined"
)


#: Text that means the model gave up (or declined) instead of returning a file.
_GIVE_UP = re.compile(
    r"unable to|not implemented|cannot (?:produce|provide|comply|complete|implement|write)|"
    r"can(?:'|\u2019)?t (?:produce|provide|comply|help|complete|implement|write)|"
    r"too (?:large|big|long|complex)|within (?:the )?(?:given|current|available) |"
    r"impossible|not feasible|\bsorry\b|\bapolog",
    re.IGNORECASE,
)
_SYNTAX = re.compile(r"SyntaxError|IndentationError|TabError")
_TRIPLE = re.compile(
    r"unterminated triple-quoted|unterminated string literal", re.IGNORECASE
)


def is_give_up(text: str) -> bool:
    """Whether ``text`` (an exception message or a failed turn) is the model declining or
    giving up on the step rather than a real error ("Unable to produce ...", "Not
    implemented", "Sorry, I can't ...")."""
    return _GIVE_UP.search(text) is not None


def hint_for(error: str) -> str | None:
    """A corrective instruction for ``error`` (text of an exception), or ``None``."""
    if _IMPORT.search(error):
        return _prompts.COACH_IMPORT
    if _BUILTIN.search(error) or re.search(r"Failed to compile", error):
        return _prompts.COACH_BUILTIN
    if "No return value" in error or "IterationLimitExhausted" in error:
        return _prompts.COACH_NO_RETURN
    if _SYNTAX.search(error):
        # The reply itself is executed as Python, so prose, an apology or a markdown fence
        # in front of the code is a SyntaxError: say which of those it was.
        if "```" in error:
            return _prompts.COACH_SYNTAX_FENCE
        if is_give_up(error):
            return _prompts.COACH_SYNTAX_PROSE
        if _TRIPLE.search(error):
            return _prompts.COACH_SYNTAX_TRIPLE
        return _prompts.COACH_SYNTAX
    if is_give_up(error):
        return _prompts.COACH_GIVE_UP
    return None


class ReplCoach(Hook):
    """Append corrective instructions to REPL errors; downgrade a bare ``raise``.

    ``max_raise_rescues`` bounds how many times per invoke a plain ``raise`` from the model
    is turned back into a turn (the turn cap still bounds the run).
    """

    def __init__(self, max_raise_rescues: int = 2) -> None:
        self.max_raise_rescues = max_raise_rescues
        self._rescues: defaultdict[str, int] = defaultdict(int)

    def on_repl_exec_complete(self, event: REPLExecComplete) -> list[Effect]:
        result = event.exec_result
        if isinstance(result, Continue) and result.exception is not None:
            hint = hint_for(f"{result.exception!r} {result.output}")
            if hint:
                return [ModifyExecResult(Continue(output="\n" + hint))]
        elif isinstance(result, Raise) and not isinstance(
            result.exception, JazException
        ):
            key = str(getattr(event, "invoke_id", ""))
            if self._rescues[key] < self.max_raise_rescues:
                self._rescues[key] += 1
                text = f"Exception raised: {result.exception}\n" + _prompts.COACH_RAISE
                hint = hint_for(str(result.exception))
                if hint:
                    text += "\n" + hint
                return [ModifyExecResult(Continue(output=text))]
        return []


@contextmanager
def quiet_repl_warnings(sink: list[str] | None = None) -> Iterator[None]:
    """Keep ``SyntaxWarning`` & co. from model-written REPL code off the terminal.

    A model that writes ``'\\w'`` in a non-raw string makes the REPL's compile emit
    ``SyntaxWarning: invalid escape sequence`` to the user's stderr. They are collected into
    ``sink`` (when given) instead. Process-wide while open, like any warnings filter.
    """
    original = warnings.showwarning

    def capture(message, category, filename, lineno, file=None, line=None):
        if issubclass(category, SyntaxWarning):
            if sink is not None:
                sink.append(f"{category.__name__}: {message}")
        else:  # not ours to hide: show everything else as usual
            original(message, category, filename, lineno, file, line)

    with warnings.catch_warnings():
        warnings.simplefilter("always", SyntaxWarning)
        warnings.showwarning = capture
        yield
