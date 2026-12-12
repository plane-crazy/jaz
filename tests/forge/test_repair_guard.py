"""Guard: a test-repair step cannot replace a valid test file with one that has no tests."""

from __future__ import annotations

import pytest

from jaz.forge import generate, improve
from jaz.forge._forge import has_pytest_tests

from .conftest import FIXED, TESTS, fenced, ret

WRONG_TESTS = TESTS.replace("== 5", "== 6")
NO_TESTS = "x = 1\n"


# --- has_pytest_tests -------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "def test_a():\n    assert True\n",
        "async def test_a():\n    assert True\n",
        "class TestThing:\n    def test_a(self):\n        assert True\n",
        "class TestThing:\n    async def test_a(self):\n        assert True\n",
        "import pytest\n\n\ndef helper():\n    pass\n\n\ndef test_b():\n    pass\n",
    ],
)
def test_has_pytest_tests_true(source):
    assert has_pytest_tests(source)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "# no new tests\n",
        "def add(a, b):\n    return a + b\n",
        FIXED,  # a plain script
        "def helper_test():\n    pass\n",  # not collected: does not start with test
        "class Helper:\n    def test_a(self):\n        pass\n",  # class is not Test*
        "class TestEmpty:\n    def helper(self):\n        pass\n",
        "def outer():\n    def test_inner():\n        pass\n",  # nested, not collected
        "def test_a(:\n",  # SyntaxError
        "(((  \n",
    ],
)
def test_has_pytest_tests_false(source):
    assert not has_pytest_tests(source)


# --- generate: repair_tests -------------------------------------------------------------


@pytest.mark.parametrize("mode", ["direct", "agent"])
@pytest.mark.parametrize(
    "bad_reply", ["script", "no_tests"], ids=["script-pasted", "no-test-functions"]
)
def test_repair_tests_cannot_wipe_existing_tests(fake, mode, bad_reply):
    wrap = ret if mode == "agent" else fenced
    wiped = FIXED if bad_reply == "script" else NO_TESTS
    model = fake(
        write_script=wrap(FIXED),
        write_tests=wrap(WRONG_TESTS),  # tests are wrong: pytest fails
        repair_tests=wrap(wiped),
        repair_script=wrap(FIXED),
    )
    result = generate("add", llm=model.llm, mode=mode, max_iterations=2)
    second = result.iterations[1]
    assert second.candidate is not None
    assert second.candidate.tests == WRONG_TESTS  # previous tests kept
    # repair_script ran against the preserved tests, not the wiped ones
    assert "assert" in model.prompts("repair_script")[-1]
    assert "== 6" in model.prompts("repair_script")[-1]
    assert any("previous tests were kept" in h for h in result.hints)
    # history/candidate stay consistent: nothing recorded holds the wiped file
    assert all(
        it.candidate is None or it.candidate.tests != wiped for it in result.iterations
    )


@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_repair_tests_with_real_tests_replaces_as_usual(fake, mode):
    wrap = ret if mode == "agent" else fenced
    model = fake(
        write_script=wrap(FIXED),
        write_tests=wrap(WRONG_TESTS),
        repair_tests=wrap(TESTS),
        repair_script=wrap(FIXED),
    )
    result = generate("add", llm=model.llm, mode=mode)
    assert result.passed, result.summary()
    assert result.candidate.tests == TESTS
    assert not any("previous tests were kept" in h for h in result.hints)


@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_repair_tests_may_replace_a_test_file_that_had_no_tests(fake, mode):
    wrap = ret if mode == "agent" else fenced
    model = fake(
        write_script=wrap(FIXED),
        write_tests=wrap(NO_TESTS),  # collected 0 tests: pytest exit 5
        repair_tests=wrap(TESTS),
        repair_script=wrap(FIXED),
    )
    result = generate("add", llm=model.llm, mode=mode)
    assert result.passed, result.summary()
    assert result.candidate.tests == TESTS


def test_repair_tests_may_replace_an_unparsable_test_file(fake):
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced("def test_a(:\n"),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    assert result.candidate.tests == TESTS


def test_a_syntax_error_in_the_repaired_tests_is_still_accepted_for_later_repair(fake):
    # Unparsable output has no tests either, so it is treated like a wiped file.
    model = fake(
        write_script=fenced(FIXED),
        write_tests=fenced(WRONG_TESTS),
        repair_tests=fenced("def test_a(:\n"),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct", max_iterations=2)
    assert result.iterations[1].candidate.tests == WRONG_TESTS


# --- improve ----------------------------------------------------------------------------


def test_characterization_repair_cannot_wipe_tests(fake):
    from .test_forge import EXTRA, IMPROVED

    model = fake(
        characterize=fenced(WRONG_TESTS),  # fails against FIXED
        fix_characterization=[
            fenced(FIXED),
            fenced(TESTS),
        ],  # first reply is the script
        improve_script=fenced(IMPROVED),
        improve_tests=fenced(EXTRA),
    )
    result = improve(FIXED, goal="add sub", llm=model.llm, mode="direct")
    assert result.passed, result.summary()
    baseline = [it for it in result.iterations if it.phase == "baseline"]
    assert (
        baseline[1].candidate.tests == WRONG_TESTS
    )  # kept, not replaced by the script


def test_improve_extra_tests_repair_cannot_wipe_them_but_no_new_tests_is_allowed(fake):
    wrong_extra = (
        "import script\n\n\ndef test_x() -> None:\n    assert script.add(1, 1) == 3\n"
    )
    model = fake(
        improve_script=fenced(FIXED),
        improve_tests=[fenced(wrong_extra), fenced(FIXED), fenced("# no new tests")],
    )
    result = improve(FIXED, TESTS, llm=model.llm, mode="direct", max_iterations=3)
    extras = [it.candidate.tests for it in result.iterations if it.candidate]
    assert extras[1] == wrong_extra  # the script-pasted reply did not wipe them
    assert extras[2] == ""  # `# no new tests` is a legitimate answer
