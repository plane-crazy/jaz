"""A scripted stand-in for the model: routes on which forge task the prompt carries.

Every reply is REPL code (JAZ's code-only protocol), so a reply of ``return '...'`` is the
agent returning that value. No API key, no network.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from jaz.llm import MockLLM

BUGGY = '''"""Add two numbers."""


def add(a: int, b: int) -> int:
    """Return a plus b."""
    return a - b


if __name__ == "__main__":
    print(add(2, 3))
'''
FIXED = BUGGY.replace("a - b", "a + b")
TESTS = """import script


def test_add() -> None:
    assert script.add(2, 3) == 5
"""

# Distinctive phrases from jaz.forge._prompts, one per task.
MARKERS = {
    "script": "Write a complete Python script",
    "tests": "Write a pytest test module for `script`",
    "characterize": "pins down the CURRENT behavior",
    "fix_tests": "The script is correct by definition: change",
    "repair": "Fix every failure in `report`",
    "improve": "Improve it according to `goal`",
}


def task_of(messages: list) -> str:
    text = "\n".join(str(m.get("content", "")) for m in messages)
    # The latest user turn decides; check the most specific markers first.
    for kind in ("fix_tests", "characterize", "improve", "repair", "tests", "script"):
        if MARKERS[kind] in text:
            return kind
    raise AssertionError("unrecognised forge task")


class FakeModel:
    """Answers each task kind from a queue of replies (the last one repeats)."""

    def __init__(self, **replies: list[str] | str) -> None:
        self.replies = {
            k: [v] if isinstance(v, str) else list(v) for k, v in replies.items()
        }
        self.calls: list[tuple[str, list]] = []

    def __call__(self, messages: list) -> str:
        kind = task_of(messages)
        self.calls.append((kind, messages))
        queue = self.replies[kind]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)


def ret(value: object) -> str:
    return f"return {value!r}"


def ret_candidate(script: str, tests: str, notes: str = "") -> str:
    return f"return Candidate(script={script!r}, tests={tests!r}, notes={notes!r})"


@pytest.fixture
def fake() -> Callable[..., FakeModel]:
    return FakeModel
