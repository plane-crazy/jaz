"""``jaz-forge improve --goal-file``."""

from __future__ import annotations

import pytest

from jaz.forge import _cli
from jaz.forge._cli import DEFAULT_GOAL, main

from .conftest import FIXED, TESTS, fenced


@pytest.fixture
def project(tmp_path):
    (tmp_path / "script.py").write_text(FIXED)
    (tmp_path / "test_script.py").write_text(TESTS)
    return tmp_path


@pytest.fixture
def goals(monkeypatch):
    """Record the ``goal`` the CLI passes to ``improve`` without running the loop."""
    seen: list[str] = []

    def fake_improve(script, tests=None, *, goal, **kwargs):
        seen.append(goal)
        from jaz.forge import ForgeResult

        return ForgeResult(status="max_iterations", iterations=[], candidate=None)

    monkeypatch.setattr(_cli, "improve", fake_improve)
    return seen


def run(project, *extra):
    return main(
        [
            "improve",
            str(project / "script.py"),
            "--tests",
            str(project / "test_script.py"),
            *extra,
        ],
        llm=object(),
    )


def test_goal_file_text_is_passed_as_goal(project, goals):
    f = project / "goal.md"
    f.write_text("# Goal\n\nAdd a --min-length option.\n", encoding="utf-8")
    run(project, "--goal-file", str(f))
    assert goals == ["# Goal\n\nAdd a --min-length option.\n"]


def test_goal_alone_still_works(project, goals):
    run(project, "--goal", "add sub")
    assert goals == ["add sub"]


def test_neither_uses_the_default_goal(project, goals):
    run(project)
    assert goals == [DEFAULT_GOAL]
    assert DEFAULT_GOAL.startswith("Refactor for clarity")


def test_goal_and_goal_file_together_exit_with_an_error(project, goals):
    f = project / "goal.md"
    f.write_text("from file")
    with pytest.raises(SystemExit, match="either --goal or --goal-file"):
        run(project, "--goal", "from flag", "--goal-file", str(f))
    assert goals == []


@pytest.mark.parametrize("content", ["", "  \n\t\n"])
def test_empty_goal_file_exits_with_an_error(project, goals, content):
    f = project / "goal.md"
    f.write_text(content)
    with pytest.raises(SystemExit, match="is empty"):
        run(project, "--goal-file", str(f))
    assert goals == []


def test_missing_goal_file_exits_with_an_error(project, goals):
    with pytest.raises(SystemExit, match="cannot read --goal-file"):
        run(project, "--goal-file", str(project / "nope.md"))
    assert goals == []


def test_goal_file_reaches_the_model_end_to_end(project, fake):
    f = project / "goal.md"
    f.write_text("Add a sub(a, b) function.", encoding="utf-8")
    model = fake(improve_script=fenced(FIXED), improve_tests=fenced("# no new tests"))
    main(
        [
            "improve",
            str(project / "script.py"),
            "--tests",
            str(project / "test_script.py"),
            "--goal-file",
            str(f),
            "--mode",
            "direct",
        ],
        llm=model.llm,
    )
    assert "Add a sub(a, b) function." in model.prompts("improve_script")[0]
