"""The task text each forge invoke is given.

Kept as plain strings beside each other so the four tasks read as one contract. The inputs
they name (`spec`, `constraints`, `script`, `report`, ...) are the invoke's keyword inputs,
which JAZ renders into the prompt and binds in the agent's REPL under those names.
"""

_COMMON = """
Rules for the script:
- It is one complete, runnable Python file named `script_name`: imports at the top, functions
  with type hints and docstrings, and an `if __name__ == "__main__":` entry point.
- Importing it must have no side effects, so the tests can `import` it.
- Respect every item in `constraints`.
Return the full source as a `str`. Build it in a variable first if that is easier (a
triple-quoted string; avoid putting triple quotes inside it), check it with
`compile(source, script_name, "exec")`, then `return` it.
""".strip()

WRITE_SCRIPT = "Write a complete Python script that implements `spec`.\n\n" + _COMMON

WRITE_TESTS = """
Write a pytest test module for `script`, which implements `spec` and is saved as
`script_name` (import it as `import {module}` or `from {module} import ...`).
- Test the behavior `spec` asks for, including edge cases and error handling, not the
  implementation's accidents. Use only the standard library and pytest (`tmp_path`,
  `monkeypatch`, `capsys` are fine); no network access.
- Every test must be a `def test_...()` function and must finish in a few seconds.
Return the full test module source as a `str`.
""".strip()

CHARACTERIZE = """
Write a pytest test module that pins down the CURRENT behavior of `script`, saved as
`script_name` (import it as `import {module}`). These tests are a safety net for a later
refactor, so they must pass against `script` exactly as it is now: treat the script as
correct by definition. Cover its public functions and its main code paths. Use only the
standard library and pytest; no network access. Return the full test module source as a `str`.
""".strip()

REPAIR = """
`previous` is a Python script and its pytest tests, written to implement `spec`; `report`
is what happened when they were run (syntax, imports, a smoke run of the script, pytest,
and lint/type checks when enabled). Fix every failure in `report`.
- Fix the script when it is wrong. Change a test only when the test itself contradicts
  `spec`; never weaken a test just to make it pass.
- Keep everything that already worked.
""".strip()

IMPROVE = """
`current` is a working Python script (`current.script`) saved as `script_name`, and
`locked_tests` are tests it must keep passing, unchanged. Improve it according to `goal`.
- Keep the script's public functions and command-line behavior compatible with
  `locked_tests`; you cannot edit them.
- In `tests`, write a pytest module with NEW tests for whatever `goal` adds or changes (it
  runs beside `locked_tests`; it may be empty if `goal` adds no behavior). Import the script
  as `import {module}`.
- If `report` is given, it is the result of your previous attempt (`current`): fix every
  failure it lists.
""".strip()

FIX_TESTS_ONLY = """
`previous.tests` were written to pin down the CURRENT behavior of `previous.script`, but
`report` shows they do not pass against it. The script is correct by definition: change
only the tests so they describe what the script really does. Return a Candidate whose
`script` is `previous.script` unchanged.
""".strip()

CANDIDATE_RULES = """
Return `Candidate(script=..., tests=..., notes=...)`: `script` and `tests` are the complete
new file sources (not diffs), `notes` one or two sentences on what you changed.
""".strip()

SELF_CHECK = """
You can call `run_checks(script, tests)` to run a candidate exactly the way it will be
judged; it returns a report. Use it before you return, and fix what it reports.
""".strip()
