"""``extract_code``: pulling the file out of a chatty model reply."""

from __future__ import annotations

import pytest

from jaz.forge._direct import NoCodeError, extract_code, is_empty_tests

CODE = "def f() -> int:\n    return 1\n"


def test_plain_fenced_block():
    assert extract_code(f"```python\n{CODE}```") == CODE


def test_prose_before_and_after():
    reply = f"Sure! Here is the file:\n\n```python\n{CODE}```\n\nLet me know if you want more."
    assert extract_code(reply) == CODE


def test_largest_python_block_wins_over_snippets():
    reply = (
        "Run it with:\n```bash\npython script.py\n```\n"
        "Usage example:\n```python\nf()\n```\n"
        f"Full file:\n```python\n{CODE}\nprint(f())\n```\n"
    )
    assert extract_code(reply).startswith("def f()")


def test_untagged_fence_and_py_tag():
    assert extract_code(f"```\n{CODE}```") == CODE
    assert extract_code(f"```py\n{CODE}```") == CODE
    assert extract_code(f"```Python3\n{CODE}```") == CODE


def test_unterminated_fence_from_a_truncated_reply():
    assert extract_code(f"Here:\n```python\n{CODE}") == CODE


def test_no_fence_uses_the_whole_reply():
    assert extract_code(CODE) == CODE


def test_no_fence_drops_leading_prose_if_that_makes_it_compile():
    reply = f"Here is the code you wanted\n\n{CODE}"
    assert extract_code(reply) == CODE


def test_code_that_contains_fence_text_in_a_string_keeps_going():
    code = 'FENCE = "```"\nprint(FENCE)\n'
    assert extract_code(f"```python\n{code}```") == code


def test_empty_reply_raises():
    for reply in ("", "   \n", "```python\n```"):
        with pytest.raises(NoCodeError):
            extract_code(reply)


def test_is_empty_tests():
    assert is_empty_tests("# no new tests\n")
    assert not is_empty_tests("def test_x():\n    pass\n")


def test_a_file_split_over_several_blocks_is_joined_when_that_makes_it_compile():
    reply = (
        "First the imports and helper:\n```python\nimport sys\n\n\ndef f():\n    return (1,\n```\n"
        "Then the rest:\n```python\n    2)\n```\n"
    )
    # Neither block compiles alone; in order they form one valid file.
    assert extract_code(reply) == "import sys\n\n\ndef f():\n    return (1,\n\n    2)\n"


def test_largest_block_still_wins_when_it_compiles():
    reply = f"```python\n{CODE}\nx = 2\n```\n```python\ny = 3\n```"
    assert "y = 3" not in extract_code(reply) and "x = 2" in extract_code(reply)
