# `jaz.forge`: generate, test and improve Python scripts

`jaz.forge` is a small workflow on top of JAZ for writing **complete, runnable Python
scripts** with a model and keeping them honest with tests:

1. **Generate** a script from a natural-language spec, with optional constraints
   (target Python version, allowed third-party dependencies, smoke-run arguments, notes).
2. **Generate pytest tests** for it, in a separate model step that sees the spec and the
   script.
3. **Run** the script and tests in a fresh temporary directory: a syntax check, an
   allowed-imports check, a smoke run (`python script.py [args]` must exit 0), pytest, and
   ruff / mypy when they are installed.
4. **Repair**: failures, tracebacks and lint output go back to the model, which returns a
   fixed script (and tests, if a test contradicted the spec), until every check passes or
   an iteration / cost / call limit is reached. Every iteration is kept.
5. **Improve** an existing script toward a goal (refactor, add a feature) while its tests
   stay green: your tests are *locked* (run unchanged every time; the model cannot edit
   them), and new tests the model writes go in a separate file.

> **Safety: this runs model-written code on your machine.** Each check is a subprocess
> with a wall-clock timeout (the whole process group is killed on POSIX), in a temporary
> directory, with credential-looking environment variables (`*_API_KEY`, `*TOKEN*`,
> `*SECRET*`, `*PASSWORD*`, `*CREDENTIAL*`) removed. That is **process isolation, not a
> security sandbox**: the code runs as you and can read your files and use the network.
> Review what it writes, or run forge inside a container or VM.

## How it uses JAZ

Each model step is a single `jaz.invoke`. The spec, the previous `Candidate` and the
`RunReport` are keyword inputs (the agent sees their `str()` and can read their fields in
its REPL), `ReturnType(str)` / `ReturnType(Candidate)` fixes what comes back, and the
values shared by every step — `constraints`, plus the optional `run_checks` tool — are
bound with `jaz.scope`, so any sub-invoke the agent starts inherits them. A single
`BudgetPool` covers the whole run (cost in USD and/or LLM calls), and `IterationLimit`
caps the turns of each step. The loop around the invokes is plain Python.

Any configured backend works: `jaz.configure(llm=...)`, a surrounding
`jaz.ConfigOverride`, or `llm=` on the call. Hooks such as `PrintLogger` or
`TrajectoryDirectoryRecorder` apply as usual when opened around the call with `with`.

## Python API

```python
import jaz
from jaz.forge import Constraints, generate, improve, run_checks
from jaz.llm import LiteLLM

jaz.configure(llm=LiteLLM(model="openai/gpt-5-mini"))   # needs OPENAI_API_KEY

result = generate(
    "A CLI that prints the N most common words in a text file. "
    "Usage: python wordfreq.py FILE [-n N]; with no FILE, print usage and exit 0.",
    script_name="wordfreq.py",
    constraints=Constraints(python_version="3.12", allowed_dependencies=[]),
    max_iterations=5,      # first attempt included
    cost_budget=1.00,      # USD for the whole run (BudgetPool); or calls_budget=
    timeout=60,            # seconds per subprocess
)
print(result.summary())               # status + one line per iteration
for name, source in result.files().items():
    open(name, "w").write(source)     # wordfreq.py, test_wordfreq.py
result.save_history("forge_history")  # every iteration's files + report + history.json

# Improve an existing script; its tests are locked.
better = improve(
    open("wordfreq.py").read(),
    open("test_wordfreq.py").read(),
    goal="Add a --min-length option that skips shorter words.",
    script_name="wordfreq.py",
    tests_name="test_wordfreq.py",
)
# better.files() -> {"wordfreq.py": ..., "test_wordfreq_extra.py": ...}

# The harness alone, no model:
report = run_checks(open("wordfreq.py").read(), open("test_wordfreq.py").read(),
                    script_name="wordfreq.py")
print(report.passed, report)
```

`generate` / `improve` options: `llm`, `max_iterations`, `max_agent_turns` (per step,
default 15), `cost_budget`, `calls_budget`, `timeout`, `run_script`, `lint` (ruff, on by
default when installed), `typecheck` (mypy, off by default), `python` (interpreter for the
checks; it needs pytest), `self_check` (give the agent a `run_checks(script, tests)` tool so
it can test inside its own step before returning) and `on_iteration` (a progress callback).

`result.status` is one of `"passed"`, `"max_iterations"`, `"budget_exhausted"` or
`"llm_error"` (a provider error such as a bad key; the message is in `result.error`).
`result.candidate` is the last passing candidate, else the latest one produced.
`improve` without tests first writes *characterization* tests that pin the script's current
behavior (repairing only the tests until they pass against the original), then locks them;
they come back in `result.generated_locked_tests` and `result.files()`.

## Command line

Installing JAZ puts `jaz-forge` on `PATH` (also `python -m jaz.forge`).

```bash
export OPENAI_API_KEY=sk-...                 # or the key for whichever provider you use
export JAZ_FORGE_MODEL=openai/gpt-5-mini     # or pass --model each time

# spec -> script.py + test_script.py, iterating until green
jaz-forge generate "A CLI that prints the N most common words in a text file" \
    -o wordfreq.py --python-version 3.12 --stdlib-only --max-cost 1.00 \
    --history-dir forge_history

# refactor / extend in place (originals saved as *.bak); your tests stay locked
jaz-forge improve wordfreq.py --tests test_wordfreq.py \
    --goal "Add a --min-length option that skips shorter words"

# no tests yet? characterization tests are generated and locked first
jaz-forge improve legacy_tool.py --goal "Split main() into small functions"

# just run the checks, no model
jaz-forge check wordfreq.py --tests test_wordfreq.py
```

Useful flags: `--allow-dep DIST` (repeatable) or `--stdlib-only`, `--run-arg ARG`
(repeatable, smoke-run arguments), `--notes "..."`, `--max-iterations`, `--max-turns`,
`--max-cost`, `--max-calls`, `--timeout`, `--no-run`, `--no-lint`, `--typecheck`,
`--self-check`, `--spec-file FILE`, `--tests-out PATH`, `--write-failed` (by default nothing
is written unless every check passed), `--api-base URL` (local OpenAI-compatible server) and
`--model copilot:<id>` (GitHub Copilot backend; needs the `copilot` extra). The exit code is
0 when everything passed, 1 otherwise.

## Example

[`examples/forge_script.py`](../examples/forge_script.py) generates a word-frequency CLI.
`python examples/forge_script.py --offline` runs it with a scripted stand-in model (no key)
so you can see a failed first attempt and its repair; set `JAZ_FORGE_MODEL` to use a real
one.

## Limitations

- Isolation is a subprocess, not a sandbox (see above).
- The checks run on one interpreter; `python_version` is told to the model, not enforced.
  Pass `python=` / run forge under the version you target.
- Allowed dependencies are checked statically from top-level imports; they are not
  installed for you. The interpreter running the checks must already have them.
- A script must be importable without side effects and its smoke run must exit 0 (use
  `--run-arg` or `--no-run` for scripts that need input).
- Model-written tests can still be wrong; repairs are told never to weaken a test, and in
  improve mode your locked tests are the real guard.
