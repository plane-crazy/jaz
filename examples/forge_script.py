"""Generate a tested Python script from a spec with ``jaz.forge``.

Real model (any LiteLLM route; export that provider's key, e.g. OPENAI_API_KEY)::

    JAZ_FORGE_MODEL=openai/gpt-5-mini python examples/forge_script.py

Offline demo (a scripted stand-in model, no key, shows one failed attempt and its repair)::

    python examples/forge_script.py --offline

Either way the result lands in ./forge_out/: the script, its tests, and every iteration's
files and report under ./forge_out/history/.

Generated code runs on this machine (a subprocess with a timeout in a temp dir, with
credential-looking environment variables removed) — that is not a security sandbox.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from jaz.forge import Constraints, generate
from jaz.llm import BaseLLM, LiteLLM, MockLLM

SPEC = """\
A command-line tool `wordfreq.py` that reads a UTF-8 text file and prints the N most
common words (case-insensitive, punctuation ignored) as `word<TAB>count`, most common
first, ties broken alphabetically. Usage: `python wordfreq.py FILE [-n N]` (default N=10).
Expose `top_words(text: str, n: int) -> list[tuple[str, int]]` for reuse. With no FILE
argument it prints the usage and exits 0.
"""

# --- the offline stand-in: a first draft with a tie-breaking bug, then the fix ---------
_DRAFT = '''"""Print the most common words in a text file."""

import argparse
import re
import sys
from collections import Counter


def top_words(text: str, n: int) -> list[tuple[str, int]]:
    """Return the n most common words, most common first."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    return Counter(words).most_common(n)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("-n", type=int, default=10)
    args = parser.parse_args(argv)
    if args.file is None:
        parser.print_usage()
        return 0
    with open(args.file, encoding="utf-8") as fh:
        for word, count in top_words(fh.read(), args.n):
            print(f"{word}\\t{count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
_FIXED = _DRAFT.replace(
    "    return Counter(words).most_common(n)",
    "    counts = Counter(words)\n"
    "    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]",
)
_TESTS = """import wordfreq


def test_counts_case_insensitively() -> None:
    assert wordfreq.top_words("The the THE cat", 1) == [("the", 3)]


def test_ties_are_alphabetical() -> None:
    assert wordfreq.top_words("pear apple pear apple fig", 3) == [
        ("apple", 2), ("pear", 2), ("fig", 1)
    ]


def test_cli(tmp_path, capsys) -> None:
    f = tmp_path / "t.txt"
    f.write_text("b a b", encoding="utf-8")
    assert wordfreq.main([str(f), "-n", "1"]) == 0
    assert capsys.readouterr().out == "b\\t2\\n"
"""


def _offline_model() -> BaseLLM:
    def reply(messages: list) -> str:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if "Fix every failure in `report`" in text:
            return (
                f"return Candidate(script={_FIXED!r}, tests={_TESTS!r}, "
                "notes='Sort ties alphabetically instead of by first appearance.')"
            )
        if "Write a pytest test module" in text:
            return f"return {_TESTS!r}"
        return f"return {_DRAFT!r}"

    return MockLLM(reply)


def main() -> int:
    if "--offline" in sys.argv:
        llm: BaseLLM = _offline_model()
    elif os.environ.get("JAZ_FORGE_MODEL"):
        llm = LiteLLM(model=os.environ["JAZ_FORGE_MODEL"])
    else:
        print(__doc__)
        return 2

    result = generate(
        SPEC,
        script_name="wordfreq.py",
        constraints=Constraints(python_version="3.12", allowed_dependencies=[]),
        llm=llm,
        max_iterations=5,
        cost_budget=None if "--offline" in sys.argv else 1.00,
        on_iteration=lambda it: print(
            f"iteration {it.index} ({it.phase}):",
            "passed" if it.passed else (it.error or str(it.report).splitlines()[0]),
        ),
    )
    out = Path("forge_out")
    out.mkdir(exist_ok=True)
    result.save_history(out / "history")
    for name, source in result.files().items():
        (out / name).write_text(source, encoding="utf-8")
    print(result.summary())
    print(f"files in {out.resolve()}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
