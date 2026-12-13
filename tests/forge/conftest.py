"""A scripted stand-in for the model: routes on which forge task the prompt carries.

In agent mode every reply is REPL code (JAZ's code-only protocol), so ``return '...'`` is the
agent returning that string; in direct mode a reply is chat text with a fenced block. No API
key, no network.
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

# One distinctive phrase per task in jaz.forge._prompts.TASKS.
MARKERS = {
    "review": "Audit `script` against `spec`",
    "fix_characterization": "change only the tests so they",
    "characterize": "Write a pytest test module that pins down",
    "improve_tests": "NEW tests only",
    "improve_script": "Improve it according to `goal`",
    "repair_tests": "Decide whether the TESTS are wrong",
    "repair_script": "by changing the SCRIPT",
    "write_tests": "Write a pytest test module for `script`",
    "write_script": "Write a complete Python script that implements `spec`",
}


def prompt_text(messages: list) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def task_of(messages: list) -> str:
    text = prompt_text(messages)
    for kind, marker in MARKERS.items():
        if marker in text:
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

    def prompts(self, kind: str | None = None) -> list[str]:
        return [prompt_text(m) for k, m in self.calls if kind in (None, k)]

    @property
    def llm(self) -> MockLLM:
        return MockLLM(self)


def ret(value: object) -> str:
    """Agent-mode reply: the REPL code that returns ``value``."""
    return f"return {value!r}"


def fenced(code: str, prose: str = "") -> str:
    """Direct-mode reply: ``code`` in a python fence, optionally with chatter around it."""
    before = f"{prose}\n\n" if prose else ""
    return f"{before}```python\n{code}```\n"


@pytest.fixture
def fake() -> Callable[..., FakeModel]:
    return FakeModel


@pytest.fixture(autouse=True)
def _no_docker_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``jaz-forge`` command sandboxes in Docker by default; the suite must not need a
    Docker daemon, so the CLI default is ``none`` here. ``test_sandbox.py`` sets it back to
    ``docker`` (with Docker mocked) to test the real default."""
    from jaz.forge import _cli, _sandbox

    monkeypatch.setattr(_cli, "DEFAULT_SANDBOX", "none")
    monkeypatch.setattr(_sandbox, "_READY", set())
