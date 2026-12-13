"""The task text of each forge step, for both modes.

Every step returns ONE file's source as a plain string. ``TASKS`` holds the task wording; its
inputs (`spec`, `script`, `tests`, `report`, ...) are named in the text. In *agent* mode they
are the invoke's keyword inputs and ``AGENT_RULES`` is appended; in *direct* mode they are
rendered as sections of a single chat message and ``DIRECT_RULES`` is appended instead.

Why ``AGENT_RULES`` is so insistent: JAZ's REPL is a restricted sandbox (no imports, no
``compile``/``exec``/``eval``, no files). A model that tries to "validate" its source there
hits errors, then often gives up with ``raise`` — which ends the invoke with no script. The
forge runs every check itself after the step, so the model must just return the text.
"""

from __future__ import annotations

from collections.abc import Mapping

AGENT_RULES = """
How to answer (the REPL is a restricted sandbox, not a Python workshop):
- Do NOT `import` anything. Do NOT call `compile`, `exec`, `eval`, `open` or `subprocess`:
  none of them exist in the REPL. Do NOT try to run, test or validate the code there; the
  forge runs and tests your file itself right after you return.
- Do NOT `raise`, apologise or refuse. This is an ordinary code-writing task and you can do
  it. If you are unsure, return your best attempt; the forge will report any failure back
  to you.
- Answer on your FIRST turn: put the file in one raw triple-quoted string and return it:
      # plan: one short line
      source = r'''...the whole file...'''
      return source
  Use a raw string (r'''...''') so backslashes such as \\w or \\n in the code stay exactly as
  written: write the file's text as it should appear on disk (a newline escape in the file is
  one backslash and an n; never double it). If the file itself contains ''' use
  r\"\"\"...\"\"\" instead.
- Your reply is run as Python code: send ONLY code. No ``` fences, no sentence before or
  after, and nothing after `return source` (no extra ''').
- Return the file's text as a plain `str`: no markdown fences, no explanation.
""".strip()

#: The variant for a step whose current file is already bound in the REPL (`script`, `tests`
#: or `extra_tests`): edit it in place instead of retyping 20 KB. `{var}` is filled in.
AGENT_EDIT_RULES = """
How to answer (the REPL is a restricted sandbox, not a Python workshop):
- `{var}` is ALREADY a variable in the REPL: it holds the current file as a `str`. Do NOT
  retype the whole file. Change it with small edits and return the edited text:
      # plan: one short line
      new = {var}.replace(r'''exact old text''', r'''new text''', 1)
      assert new != {var}, "the old text did not match"
      return new
  Several changes: keep editing (`new2 = new.replace(...)`, each followed by its own
  `assert`), then `return` the last one. The old text must match the file character for
  character: copy a short, unique piece (one line, or a function's `def` line plus the
  lines you change). If an `assert` fails, fix the old text and try again; the file is
  unchanged.
- Fixing a finding in `report` usually takes a one-line edit. Change only what the report or
  the task requires and keep everything else exactly as it is.
- Only when most of the file really has to change may you return a complete file:
  `source = r'''...'''` then `return source`.
- Inside r'''...''' write text exactly as it should appear in the file: a newline escape is
  one backslash and an n, never two. If a piece of text contains ''' use r\"\"\"...\"\"\".
- Do NOT `import` anything. Do NOT call `compile`, `exec`, `eval`, `open` or `subprocess`:
  none of them exist in the REPL. Do NOT try to run or test the code there; the forge runs
  and tests your file itself right after you return.
- Do NOT `raise`, apologise or refuse, and do not say the file is too large: you are not
  retyping it. If unsure, make the smallest edit you are confident in and return it.
- Your reply is run as Python code: send ONLY code. No ``` fences, no sentence before or
  after, and nothing after the `return` line.
""".strip()

#: Which input holds the file a step is about to change, per task kind.
EDITABLE_INPUT = {
    "repair_script": "script",
    "improve_script": "script",
    "repair_tests": "tests",
    "fix_characterization": "tests",
    "improve_tests": "extra_tests",
}


def agent_rules(kind: str, inputs: Mapping[str, object]) -> str:
    """The REPL rules for a step: edit-in-place when the file it changes is already bound."""
    var = EDITABLE_INPUT.get(kind)
    value = inputs.get(var) if var else None
    if var and isinstance(value, str) and value.strip():
        return AGENT_EDIT_RULES.replace("{var}", var)
    return AGENT_RULES


DIRECT_RULES = """
Reply with the complete file in exactly ONE fenced block:

```python
# the whole file here
```

Put no other code blocks in the reply and keep any prose outside the block to a sentence.
""".strip()

_SCRIPT_RULES = """
Rules for the script:
- One complete, runnable Python file named `script_name`: imports at the top, functions with
  type hints and docstrings, and an `if __name__ == "__main__":` entry point.
- Importing it must have no side effects, so the tests can import it.
- Respect every item in `constraints`, in particular the "Smoke run" line: it says exactly
  how the forge will start the script and that it must exit 0. Use argparse for command-line
  arguments (the forge then runs it with `--help`), put the work in functions, and make
  `main(argv=None)` testable.

Secure coding (the forge checks the script for these):
- Never use `eval`, `exec`, `pickle.loads` on untrusted data, or unsafe `yaml.load`
  (`yaml.safe_load` instead). Run programs with a list of arguments
  (`subprocess.run([...], check=True)`), never `shell=True` or `os.system`.
- Treat inputs and file paths as untrusted: validate them, and when writing or extracting
  under a root directory resolve the path and confirm it stays inside
  (`target = (root / name).resolve(); if not target.is_relative_to(root.resolve()): raise ...`).
- Use parameterized SQL queries (`?` placeholders), `tempfile` for temporary files (never
  hardcoded `/tmp/name`), `secrets` for tokens and keys, and SHA-256 or stronger for hashing.
  Give network calls an explicit `timeout=` and keep TLS certificate verification on.
- Do not call `os.chmod` (or `Path.chmod`) unless `spec` asks for it. When a file really must
  be executable use `0o700` (or `0o744`); never `0o755`, `0o775` or `0o777`: the security
  check rejects any mask that gives the group execute or others write permission.
- Never hardcode credentials, passwords or tokens, and never log secrets. Fail closed: on
  invalid input, print a clear error and exit non-zero.
""".strip()

_TEST_RULES = """
- Use only the standard library and pytest (`tmp_path`, `monkeypatch`, `capsys` are fine);
  no network access. Each test is a `def test_...()` that finishes in a few seconds.
- Make the tests pass on both Windows and Linux: take files from `tmp_path` and build paths
  with `pathlib.Path` or `os.path.join` (never hardcoded `/` path strings or `/tmp`), and
  never create files in the current working directory.
- Make negative, boundary and filter-exclusion fixtures genuinely exercise the branch under
  test instead of passing trivially: give same-size/different-content files equal byte
  lengths, and give files meant to be excluded by an extension or size filter otherwise
  identical content, so the filter itself is what excludes them.
- Import the script by its module name (the file name in `script_name` without `.py`).
""".strip()

# For tests that check a spec (not for characterization tests, which pin down what a script does).
_SPEC_TEST_RULES = """
- Derive every expected value from `spec`, never from what the script currently does. If the
  script breaks the spec, write the test the spec demands: it must FAIL on the bug, so the
  repair step fixes the script.
- Test the spec's safety rules as well as its happy path. For anything that removes or modifies
  files, filters items, writes a script, or has a skip/cancel/dry-run mode, assert that kept,
  excluded or skipped items are NOT removed, altered, or listed in generated output, and that
  dry-run/skip/cancel leaves every file untouched (compare contents before and after).
- Run the code on real directories under `tmp_path` that are not the working directory; do not
  `monkeypatch` away path resolution or error handling, so bugs there (such as assuming the
  current directory) show up.
""".strip()

TASKS: dict[str, str] = {
    "write_script": f"""
Write a complete Python script that implements `spec`.

{_SCRIPT_RULES}
""".strip(),
    "write_tests": f"""
Write a pytest test module for `script`, which implements `spec`.
- Test the behavior `spec` asks for, including edge cases and error handling, not the
  implementation's accidents.
{_SPEC_TEST_RULES}
{_TEST_RULES}
""".strip(),
    "repair_script": f"""
`script` was written to implement `spec`; `tests` are its pytest tests; `report` is what
happened when the forge ran them (syntax, imports, a smoke run of the script, pytest, and
lint/type checks when enabled). Fix every failure in `report` by changing the SCRIPT.
Return the complete corrected script, keeping everything that already worked. If `note` is
given, read it: it says which attempt you are fixing. A `review` entry in `report` is an audit
against `spec` that found a concrete bug in the script: fix it, and treat tests that disagree
with `spec` as wrong.

{_SCRIPT_RULES}
""".strip(),
    "repair_tests": f"""
`script` implements `spec`; `tests` are its pytest tests; `report` shows what failed: a pytest
failure, no tests collected (the module needs `def test_...()` functions), or lint/type errors
in the test file. Decide whether the TESTS are wrong (they contradict `spec`, test something
`spec` does not ask for, depend on the platform, or have errors of their own). If so, return
the complete corrected test module. If the tests are right, return them unchanged. If `note` is
given, read it. Never weaken a test just to make it pass. A `review` entry in `report` is an
audit against `spec`: if a test asserts what the finding calls a bug, rewrite it to assert what
`spec` requires (it will fail until the script is fixed, which is intended).
{_SPEC_TEST_RULES}
{_TEST_RULES}
""".strip(),
    "improve_script": f"""
`script` is a working Python script saved as `script_name`. Improve it according to `goal`.
`locked_tests` are tests it must keep passing, unchanged; keep its public functions and
command-line behavior compatible with them. If `report` is given, it is the result of the
previous attempt (`script` is that attempt; `extra_tests` are the new tests written for it):
fix every failure it lists (a `review` entry is an audit against `goal` that found a concrete
bug). If `note` is given, read it. Return the complete new script.

{_SCRIPT_RULES}
""".strip(),
    "improve_tests": f"""
`script` was just improved according to `goal`; `locked_tests` already exist and run beside
whatever you write. Write a pytest module with NEW tests only for what `goal` adds or
changes. If `goal` adds no new behavior, return just the comment `# no new tests`. If
`extra_tests` and `report` are given, they are the previous attempt and its result: return
a corrected module. If `note` is given, read it. A `review` entry in `report` is an audit
against `goal`: if a test asserts what the finding calls a bug, rewrite it to assert what `goal`
requires (it will fail until the script is fixed, which is intended).
{_SPEC_TEST_RULES.replace("`spec`", "`goal`")}
{_TEST_RULES}
""".strip(),
    "characterize": f"""
Write a pytest test module that pins down the CURRENT behavior of `script`. These tests are a
safety net for a later refactor, so they must pass against `script` exactly as it is now:
treat the script as correct by definition. Cover its public functions and main code paths.
{_TEST_RULES}
""".strip(),
    "fix_characterization": f"""
`tests` were written to pin down the CURRENT behavior of `script`, but `report` shows they do
not pass against it. The script is correct by definition: change only the tests so they
describe what the script really does. Return the complete corrected test module.
{_TEST_RULES}
""".strip(),
}

SELF_CHECK = """
You can call `run_checks(script, tests)` to run a candidate exactly the way it will be
judged; it returns a report. (Only that tool; do not import or compile anything yourself.)
""".strip()

# Corrective text fed back to the model; see `jaz.forge._coach`.
COACH_IMPORT = (
    "forge: imports are NOT available in the REPL, and you must not run the code there. "
    "`import re` etc. belong INSIDE the source text you return, not in the REPL. Do not "
    "validate anything: put the whole file in `source = r'''...'''` and `return source` now."
)
COACH_BUILTIN = (
    "forge: `compile`, `exec`, `eval`, `open` and `subprocess` do not exist in the REPL. "
    "Do not try to check your code here; the forge compiles and tests it after you return. "
    "Put the whole file in `source = r'''...'''` and `return source` now."
)
COACH_RAISE = (
    "forge: do not `raise`: that throws your work away. Return your best attempt as a `str` "
    "(`return source`, or `return new` after editing the file already bound as `script` / "
    "`tests` with `.replace(...)`) and the forge will report any failure back to you."
)
COACH_NO_RETURN = (
    "forge: you must end a turn with `return <the file text as a str>`; printing does not "
    "return it. Edit the file already bound as `script` (or `tests`): `new = script.replace("
    "old, new, 1)`, `return new`; or put a whole file in `source = r'''...'''` and "
    "`return source`."
)

COACH_SYNTAX_FENCE = (
    "forge: your reply is run as Python code, so a markdown fence (```) is a SyntaxError. "
    "Send ONLY code, starting with `# plan:` or `new = script.replace(...)` / "
    "`source = r'''`, with no ``` line and no sentence around it."
)
COACH_SYNTAX_PROSE = (
    "forge: your reply is run as Python code, so a sentence of prose (or an apology) is a "
    "SyntaxError. Do not refuse or explain: this is a normal code edit. Send ONLY code, e.g. "
    "`new = script.replace(r'''old line''', r'''new line''', 1)`, an `assert new != script`, "
    "and `return new`."
)
COACH_SYNTAX_TRIPLE = (
    "forge: the triple-quoted string is not closed correctly (usually an extra `'''` after "
    "`return` or a stray `'` in a sentence before the code). Close `r'''...'''` exactly once, "
    "put `return source` on its own line after it, and write nothing after that line."
)
COACH_SYNTAX = (
    "forge: your reply is run as Python code and it has a syntax error. Send ONLY valid "
    "code: a short `script.replace(...)` edit followed by `return new` (or "
    "`source = r'''...'''` and `return source`)."
)
COACH_GIVE_UP = (
    "forge: do not give up and do not raise: the file is NOT too large to change, because "
    "you do not have to retype it. The current file is already in the REPL variable "
    "(`script` or `tests`): make one small `.replace(old, new, 1)` edit for the first thing "
    "the report asks for, `assert new != script`, and `return new`. The forge re-runs the "
    "checks and tells you what is left."
)

REVIEW_SYSTEM = (
    "You are a meticulous code reviewer who audits a program against its specification. You "
    "report only concrete bugs, never style."
)

REVIEW_TASK = """
Audit `script` against `spec`. Every automated check already passes (syntax, smoke run, the
tests), so look only for concrete semantic bugs: behavior that violates `spec`, or a test that
asserts something `spec` does not allow (a test that codifies a bug).
Check in particular:
- items that must be kept, excluded or skipped being removed, altered or listed in generated
  output (for example a generated output script that removes the file it was meant to keep);
- skip, cancel or dry-run modes that still change files;
- wrong command-line semantics (defaults, exit codes, flags that do the opposite);
- error handling that assumes the current working directory or leaves partial changes behind.
Do not report style, naming, missing nice-to-haves, or anything you are unsure of. Each bug
needs the function involved, the `spec` requirement it breaks, and an input that triggers it.

Reply in exactly one of these formats, with nothing else:
- the single word PASS if you find no concrete bug;
- otherwise one bullet per bug, each line starting with "- ".
""".strip()
