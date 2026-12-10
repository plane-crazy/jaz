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

## Modes: `agent`, `direct`, `auto`

Every model step produces **one file's source as a plain string** (a script, or a pytest
module). There are two ways to get it, picked with `--mode` / `mode=`:

- **`agent`**: each step is a single `jaz.invoke`. The spec, the previous script/tests and the
  `RunReport` are keyword inputs (the agent sees their `str()`), `ReturnType(str)` fixes what
  comes back, the values every step shares (`constraints`, plus the optional `run_checks`
  tool) are bound with `jaz.scope`, and `BudgetPool` / `IterationLimit` cap spend and turns.
  This suits strong hosted models.
- **`direct`**: each step is one plain chat completion that asks for the file in a single
  fenced `` ```python `` block, which is then extracted (see below). There is no REPL, so
  nothing can go wrong in it; this is what small and local models (llama-3.1-8B, qwen2.5-coder
  via Ollama / LM Studio / vLLM) need.
- **`auto`** (the default): `direct` when the backend looks local, `agent` otherwise. "Looks
  local" means a custom `--api-base`/`api_base`/`base_url`, a LiteLLM `ollama/...`,
  `ollama_chat/...`, `lm_studio/...`, `hosted_vllm/...`, `vllm/...` or `llamafile/...` route, or
  the SGLang backend. And in `auto`, if the agent REPL itself fails a step (the model raises,
  never returns, trips on a forbidden builtin), the run switches to `direct` for the rest of
  the run and says so.

**Why `auto` and not plain `agent`:** the agent REPL is a restricted sandbox (no imports, no
`compile`/`exec`/`eval`) and expects the model to follow a code-only protocol. Strong models do;
small ones don't, and a failed agent round on a slow local model costs minutes. A plain chat
completion with a fenced block is the format every chat model already knows. `agent` stays the
default for hosted models because it makes the model's output typed (`ReturnType(str)`) and
gives you JAZ's hooks, tracing and budgets for free.

### What the agent steps tell the model

Every agent step is told to return the file on its **first turn** in a raw string
(`source = r'''...'''` then `return source`), and **not** to `import`, call
`compile`/`exec`/`eval`, run or test anything in the REPL (the forge runs all checks itself), or
`raise`. A raw string matters: a regex such as `\w` or a `\n` in the generated code would
otherwise be corrupted or raise `SyntaxWarning`.

When a small model does it anyway, forge coaches it instead of letting it spiral:

- `ImportError ... forbidden in the REPL`, `NameError: name 'compile' is not defined` and the
  like get a one-line corrective instruction appended to the REPL feedback ("imports are not
  available; put the whole file in a raw string and `return source` now").
- A bare `raise Exception("Cannot import modules in the REPL")` (the model giving up) is turned
  back into a turn, twice per step, with "do not `raise`; return your best attempt".
- A step that dies anyway tells the next attempt why (`previous_attempt_problem`).
- `SyntaxWarning`s that model-written REPL code triggers are captured into
  `result.repl_warnings` instead of printed on your terminal.
- The per-step turn cap defaults to **6** (was 15): a step that goes right takes 1-2 turns, and
  on a slow local model each wasted turn is minutes.
- When a round fails inside the agent, `jaz-forge` prints
  `hint: the model struggled with the agent REPL; try --mode direct, ...`.

### How direct mode extracts the file

`extract_code` takes the **largest** fenced block tagged `python`/`py`; else the largest
untagged block; else any block. A reply cut off mid-block still yields its code. With no fence
at all the whole reply is used, minus leading chatter lines if that makes it compile. Prose
before or after the block is ignored. An empty reply is a failed iteration (not a crash), with
the hint that a larger or code-tuned model may do better.

Budgets (`--max-calls`, `--max-cost`) cover both modes: forge meters the backend and gives each
agent step a `BudgetPool` with what is left.

Any configured backend works: `jaz.configure(llm=...)`, a surrounding `jaz.ConfigOverride`, or
`llm=` on the call.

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

`generate` / `improve` options: `llm`, `mode` (`"auto"` | `"agent"` | `"direct"`),
`max_iterations`, `max_agent_turns` (agent mode, per step, default 6), `cost_budget`, `calls_budget`, `timeout`, `run_script`, `lint` (ruff, on by
default when installed), `typecheck` (mypy, off by default), `python` (interpreter for the
checks; it needs pytest), `self_check` (give the agent a `run_checks(script, tests)` tool so
it can test inside its own step before returning) and `on_iteration` (a progress callback).

`result.hints` holds plain-words advice (e.g. try `mode="direct"`) and
`result.iterations[i].mode` says how each round was driven.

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

# a local model (LM Studio / Ollama / vLLM): direct mode is picked automatically
jaz-forge generate "A CLI that prints the N most common words in a file" -o wordfreq.py \
    --stdlib-only --model openai/llama-3.1-8b-instruct --api-base http://HOST:1234/v1 \
    --mode direct --max-calls 30 --llm-timeout 300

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

Useful flags: `--mode {auto,agent,direct}`, `--llm-timeout SECONDS`, `--allow-dep DIST` (repeatable) or `--stdlib-only`, `--run-arg ARG`
(repeatable, smoke-run arguments), `--notes "..."`, `--max-iterations`, `--max-turns` (agent mode, default 6),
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
