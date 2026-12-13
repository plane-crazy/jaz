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

> **Safety.** The `jaz-forge` command runs the code a model wrote inside a **Docker sandbox by
> default** (see [Docker sandbox](#docker-sandbox)): only the smoke run and pytest execute that
> code, and they run in a throwaway container with no network. With `--nosandbox` (or from
> Python, where `sandbox="none"` is the default) each check is instead a subprocess with a
> wall-clock timeout (the whole process group is killed on POSIX), in a temporary directory,
> with credential-looking environment variables (`*_API_KEY`, `*TOKEN*`, `*SECRET*`,
> `*PASSWORD*`, `*CREDENTIAL*`) removed. That is **process isolation, not a security
> sandbox**: the code runs as you and can read your files and use the network. Review what it
> writes, or run forge inside a container or VM.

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
- The per-step turn cap defaults to **10**: a step that goes right takes 1-3 turns, and on a slow
  local model each wasted turn is minutes (see `--repl-iterations`).
- When a round fails inside the agent, `jaz-forge` prints
  `hint: the model struggled with the agent REPL; try --mode direct, ...`.

### Editing in place, give-ups and call budgets (agent mode)

Steps that change an existing file (`repair_script`, `improve_script`, `repair_tests`,
`fix_characterization`, and `improve_tests` when there are previous tests) are told that the
current file is **already a REPL variable** (`script`, `tests` or `extra_tests`) and to change it
with `new = script.replace(old, new, 1)` + `assert new != script` + `return new` instead of
retyping the whole file. A small local model that is asked to re-type a 20 KB script on every
repair tends to copy the line the report complained about unchanged, mangle a quote, or give up
("It's huge ... we cannot write all here"); an edit is a few dozen tokens. Writing a new file
still uses the whole-file answer. Both variants say: send only code (no markdown fence, no
sentence before or after, nothing after the `return`), never apologise, refuse or `raise`, and
write backslashes as they should appear on disk (`\n`, not `\\n`).

When it goes wrong anyway:

- The REPL runs the reply as Python, so a fence or an apology is a `SyntaxError`. The coach
  appends a specific instruction (fence / prose or apology / unclosed `'''` / other syntax error).
- A `raise` that says "Unable to produce ...", "Not implemented", "too large" and the like is a
  give-up. The forge retries the step **once** with `previous_attempt_problem` pointing at the
  bound variable (if at least 3 calls are left), and adds a `hint:`.
- A script step that returns a stub (under 30% of a script of 1500+ characters) or an apology
  is rejected as a failed iteration instead of replacing the script.
- `note_failure` words the next attempt's problem as "this step is an edit, not a rewrite".

**Call budgets.** `--max-calls` is the budget of **one stage** (each pipeline stage gets its
own), and every REPL turn of an agent step and every review is one call. A stuck agent step can
use `--repl-iterations` calls and an iteration can have two steps (script and tests), so
`--max-iterations N` needs up to `N x 2 x --repl-iterations + <review passes>` calls to be
reachable; the CLI warns on stderr when `--max-calls` is below `--max-iterations` or, for
`--max-iterations` above 10, below that bound. When a stage runs out the error reads
`stage LLM-call budget of 200 used up: 193 calls were used before this step, the 7 left for it ran
out (--max-calls is counted per stage)`, the summary shows `LLM calls: 200 of 200 used; 83 of
them in agent steps that ended without a result`, and a `hint:` explains the arithmetic.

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

## How a candidate is judged

Each round writes the script and its tests to a fresh temp directory and runs these checks
(`jaz-forge check` runs the same ones):

| check | passes when | notes |
|---|---|---|
| `syntax` | both files compile | if not, the rest are skipped |
| `imports` | only allowed imports (when a dependency constraint is set) | names each offending module with file and line |
| `smoke` | the script exits 0 | see below; the report shows the command, exit code, stdout and stderr |
| `pytest` | every test passes | |
| `ruff` | no *real errors* | advisory otherwise, see below |
| `mypy` | (opt-in, `--typecheck`) | |
| `security` | the script has no ruff `S` (bandit) findings, see below | script only; on by default, `--no-security-check` skips it; needs ruff |

### The smoke run, and why it is not just `python script.py`

A bare run of an argparse CLI that requires a file exits 2, which says nothing about whether the
script works, and it made every round fail with no way for the model to know why. So:

- **You pass `--run-arg ARG ...` (or `Constraints(smoke_args=[...])`):** exactly
  `python script.py ARG ...` is run, and must exit 0. `--run-arg` with nothing else cannot
  express "no arguments"; pass `smoke_args=()` in Python for a forced bare run.
- **Otherwise (the default):** if the script imports `argparse`/`optparse`/`click`/`typer`/
  `fire`/`docopt`, the smoke run is `python script.py --help`, which exits 0 for any argument
  parser and proves the script starts, imports and builds its parser. Otherwise it is a bare
  `python script.py`, so a script that reads `sys.argv` must print usage and exit 0 when given
  none.

The contract is part of the `constraints` text every step sees ("Smoke run: ..."), so the model
knows how the script will be started *before* it writes it. Behaviour beyond `--help` is the
tests' job (they call `main(argv)`), which is why the prompts ask for a testable `main(argv=None)`.
When the smoke run fails, the feedback is: the command that ran, `exit code: N`, stdout and
stderr, plus one sentence on the rule it broke.

### Lint is advisory

Small models produce unused imports and long lines constantly; letting ruff fail the round
meant no round ever passed. By default the ruff findings are **in the report** (so the model
sees them when it repairs something else) but do **not fail the check**, except ruff's
real-error rules `E9`, `F63`, `F7` and `F82` (syntax errors, invalid comparisons, undefined
names), which still do. `--strict-lint` / `strict_lint=True` fails on any finding; `--no-lint`
skips ruff. A round with only advisory findings counts as passed.

### Automatic safe lint fixes

When ruff is installed (and lint is on), `ruff check --fix` (safe fixes only, never
`--unsafe-fixes`; unused imports, import sorting, ...) runs on each candidate **before** it is
judged, and the cleaned source is what is checked, recorded and written. Only files the model
wrote are touched: in `generate`, the script and tests; in `improve`, the script and the new
`extra` tests. Your locked tests (and, while characterization tests are being written, the
original script) are never modified. With no ruff, or if it fails, the fix is skipped.

### Which step repairs what

Each repair round asks the model to look at the tests first only when they may be at fault:
a pytest collection/import/fixture error, an assertion or exception raised in the tests file (the
deepest project frame of the traceback decides), a test file with no `test_*` functions (pytest
exit code 5), a syntax error in the tests, or ruff/mypy findings in the tests file. Failures
that were raised inside the script (`NameError` in `script.py`...) or in a locked test file, and
smoke/import failures and lint findings in the script, go straight to the script repair. If the
same pytest failure repeats on two rounds running, the tests are looked at anyway, with a note
(Unix-only paths, files outside `tmp_path`, wrong expectations). If every failure is the tests'
own mistake (lint findings in the tests file, or a library call made by the tests that raised,
such as `Path.mkdir()` -> `FileExistsError`), the script is left alone. In `improve` the same
logic applies to the new tests only; locked tests never change.

pytest runs with `--tb=short`, and each check's output in a repair prompt is capped at 6,000
characters (head and tail kept, `[... truncated N characters ...]` in between, the pytest
`short test summary info` block always kept) so a failure cannot overflow a small model's
context. The test-writing prompts also ask for `tmp_path` and `pathlib` paths so tests pass on
Windows and Linux.

### Security check

By default the **script** (never the test files, where `assert` and fixture strings would trip
the rules) is checked with ruff's bandit rules: `ruff check --select S --ignore
S110,S112,S404,S603`. A finding fails the round and goes back to the model in the report, which
repairs the script (the tests are not rewritten for a security-only failure). The ignored
rules are `S110`/`S112` (`try: ... except: pass/continue`, ordinary error handling in CLIs) and
`S404`/`S603` (importing and calling `subprocess` with a list of arguments). Still enforced are,
among others, `shell=True` (`S602`), `os.system` (`S605`), partial executable paths (`S607`),
`eval`/`exec`/`pickle`/unsafe `yaml.load` (`S307`, `S301`, `S506`), SQL built by string
formatting (`S608`), hardcoded passwords and secrets (`S105`-`S107`), weak hashes and random
(`S324`, `S311`), hardcoded temp paths (`S108`), disabled TLS verification (`S501`), unsafe
XML (`S314`-`S320`), `tarfile.extractall` (`S202`), binding `0.0.0.0` (`S104`) and `assert` in
a script (`S101`). The script prompts carry matching secure-coding rules.

The generated script's `os.chmod`/`Path.chmod` **literal masks** are narrowed before the check
(`0o755` becomes `0o744`: the group/other write and execute bits are cleared, so the owner keeps
the executable bit): ruff's `S103` rejects any mask with group-execute or others-write, and a
local model re-typed `os.chmod(path, 0o755)` unchanged for 20 repairs in a row. The change only
ever makes a mask stricter and is noted as a `hint:`. The security report now names a fix for
the common rules (`S103`, `S108`, `S324`, ...), and a repair whose only failing check is
security gets a note naming the flagged source line, saying to change nothing else, and, if the
same finding survived three attempts, to make exactly that edit.

`--no-security-check` (or `security_check=False`) turns it off; without ruff installed it is
skipped.

### Best-so-far

Rounds can get worse (a repair that fixes the logic but breaks the syntax). Every report has a
score: failed checks weighted `syntax` 1000 > `imports` 100 > `smoke` / `pytest` 10 (pytest plus
its failing-test count, up to 9) > `ruff` / `mypy` 1. Repairs start from the **best-scoring**
candidate so far (ties go to the latest; the exception is a latest attempt whose script is
sound and whose only failure is its own tests, which is then repaired instead), and when the
base is not the latest the progress label says so (`repairing script (after failed pytest in
attempt #3)`) and the model is told
("attempt #5 made things worse and was discarded; you are fixing attempt #3"). If nothing
passes, `result.candidate` (and `--write-failed`) is the best candidate, not the last one;
`result.best_index` and the summary say which round it was.

Each round's raw model replies are saved as `replies.txt` in `--history-dir`, so you can see
exactly what the model wrote around its code block.

## Docker sandbox

`jaz-forge generate`, `improve` and `check` run **only the steps that execute generated code**,
the `smoke` run and `pytest`, in a hardened container. The static checks (`syntax`, `imports`,
`ruff`, `mypy`) only read the source and stay on the host, with your tool versions and speed.
Each container is started with `docker run --rm` and:

- `--network=none`, a `--read-only` root filesystem and a 256 MB `--tmpfs /tmp` (pytest's
  `tmp_path` lives there, via `--basetemp=/tmp/pytest-tmp`);
- the temporary workspace mounted **read-only** at `/work` (`-v <dir>:/work:ro -w /work`);
- `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--user 65534:65534`;
- `--pids-limit=256`, `--memory=1g`, `--cpus=2`;
- none of your environment variables: only `PYTHONDONTWRITEBYTECODE`, `PYTHONIOENCODING`,
  `PYTHONPATH`, `HOME=/tmp` and `TMPDIR=/tmp`.

**One container per check run.** The smoke run and pytest of one `run_checks` call (one
iteration) share a single container: it is started detached (`docker run --detach ... python -c
"sleep"`), each check runs inside it with `docker exec` and keeps its own timeout and its own
result, `/tmp` is emptied between the two so nothing the smoke run left there reaches pytest,
and `docker rm -f` removes it when the checks are done. If a check times out, its process may
still be running inside the container, so that container is thrown away and a fresh one is
started for the next check. The container is also removed on a failure or Ctrl+C. If the
syntax check fails, nothing executes the code and no container is started.

Every container gets a unique `--name jaz-forge-<id>`; on a timeout (or Ctrl+C) forge runs
`docker rm -f <name>`, so none is left running.

**Before the first model call** (and before `check` runs anything) forge verifies that the
`docker` CLI is on `PATH` and `docker info` succeeds, and that the image exists. If Docker is
missing or stopped, the run stops at once with a message that says to start Docker Desktop /
the daemon or pass `--nosandbox`: no LLM calls are wasted.

The default image is `jaz-forge-sandbox:py312`. If it does not exist forge builds it once from
`FROM python:3.12-slim` + `pip install pytest` (one status line explains the pause; it needs
network access for that first build only). `--sandbox-image IMAGE` uses your own image, which
must already exist and contain `python` and `pytest` (and any packages the script may import:
the default image has the standard library and pytest only, so scripts that need third-party
packages need a custom image, or `--nosandbox`). The sandbox's Python is the image's (3.12 by
default), not the one running forge.

Differences you will notice: the script cannot write into its own directory (it is read-only;
write to `tmp_path` / `/tmp`), has no network, and cannot see your files. Containers are only
as strong as Docker's isolation; this is not a guarantee against a runtime or kernel bug.

```
jaz-forge generate "..." -o tool.py                       # sandboxed (default)
jaz-forge generate "..." -o tool.py --sandbox-image my/py:3.13
jaz-forge generate "..." -o tool.py --nosandbox           # as before: local subprocess
jaz-forge generate "..." -o tool.py --no-sandbox          # same thing
```

**Windows 11.** Install Docker Desktop (WSL 2 backend), start it and wait for "Engine running".
Keep running `jaz-forge` from PowerShell as usual: only the `smoke` and `pytest` steps go
through `docker run`, and the CLI itself stays on Windows. forge's temporary workspace is under
`%TEMP%` (inside your user profile), which Docker Desktop shares with its Linux VM by default,
so the `-v C:\Users\...\Temp\jaz-forge-xxxx:/work:ro` mount works without setup. The first
run builds the image (a short pull of `python:3.12-slim`); after that it is instant. If you
see "Docker is installed but its daemon is not reachable", Docker Desktop is not running yet.
On a Linux host with SELinux enforcing, forge adds the `z` label to the mount automatically.

From Python the default is unchanged, for backward compatibility:
`generate(..., sandbox="docker", sandbox_image=None)`, `improve(...)` and
`run_checks(..., sandbox="docker")` opt in, and a missing Docker raises
`jaz.forge.SandboxError` before any model call (`jaz.forge.ensure_docker_sandbox()` runs the
preflight on its own).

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
    max_iterations=10,      # first attempt included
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
`max_iterations`, `max_agent_turns` (agent mode, per step, default 10), `cost_budget`, `calls_budget` (default 30 LLM calls), `timeout`, `run_script`, `lint` (ruff, on by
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
    --mode direct --max-calls 30 --llm-timeout 900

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

# a folder of stage files: 00-* generate, 01-*, 02-* improve; tests locked forward,
# every passing stage checkpointed (see "Pipelines" below)
jaz-forge pipeline specs/ -o wordfreq.py --resume
```

Useful flags: `--mode {auto,agent,direct}`, `--llm-timeout SECONDS` (default 900; `0` = the provider's default), `--reasoning-effort {low,medium,high,off}` (default low: sent as `reasoning_effort` to models that take it, including local OpenAI-compatible servers behind `--api-base`; `off` sends nothing; models that do not reason, such as `gpt-4o`, get a note and the parameter is left out), `--review [N]` (audit the passing script against the spec, bare `--review` = 1 pass, `--review N` = up to N passes; see "Spec review"), `--max-tokens N` (default 10000: the longest reply the model may write per request; `0` = the provider's own default; not supported by the Copilot backend, where it is ignored with a note), `--api-key KEY`, `--allow-dep DIST` (repeatable) or `--stdlib-only`, `--run-arg ARG`
(repeatable, explicit smoke-run arguments; default `--help` for argparse scripts), `--notes "..."`, `--max-iterations` (default 10), `--max-turns N` / `--repl-iterations N` (agent mode, default 10: REPL turns per model step, `0` = unlimited; no effect in `--mode direct`; each turn counts against `--max-calls`. Raise it further when a local model keeps ending steps with `No return value after 6 REPL iterations`),
`--max-cost`, `--max-calls` (default 30; `0` = unlimited), `--timeout`, `--nosandbox` / `--no-sandbox`, `--sandbox-image IMAGE`, `--no-run`, `--no-lint`, `--no-security-check`, `--strict-lint`, `--typecheck`,
`--self-check`, `--spec-file FILE`, `--tests-out PATH`, `--write-failed` (by default nothing
is written unless every check passed), `--goal-file FILE` (read the `improve` goal from a
text/Markdown file; cannot be combined with `--goal`), `--api-base URL` (local OpenAI-compatible server) and
`--model copilot:<id>` (GitHub Copilot backend; needs the `copilot` extra). The exit code is
0 when everything passed, 1 otherwise.

Starting a new script? `docs/spec-template.md` is a reusable spec template (purpose, CLI
interface, behavior, output and exit codes, dependencies, edge cases, required tests); fill
it in and pass it with `jaz-forge generate --spec-file docs/spec-template.md`.

## Pipelines: build a script in stages

A big script is easier to get right in steps. `jaz-forge pipeline <spec-dir> -o script.py` takes
a folder with one Markdown (or text) file per stage:

```
specs/
  00-core.md         # stage 0: the original spec          -> generate
  01-fs-context.md   # stage 1: what to add or change      -> improve
  02-reports.md      # stage 2: ...                        -> improve
  README.md          # ignored (so are hidden files)
```

```bash
jaz-forge pipeline specs/ -o dupfinder.py --stdlib-only --model openai/llama-3.1-8b-instruct \
    --api-base http://HOST:1234/v1                  # run every stage
jaz-forge pipeline specs/ -o dupfinder.py --resume    # after a failure: pick up where it stopped
jaz-forge pipeline specs/ -o dupfinder.py --from-stage 02   # redo stage 2 onward
```

- **Order.** Files named `<number>-<name>.md|txt` (or `<number>_...`) run in numeric order
  (`00-`, `01-`, `10-`); other files are then ignored. With no numbered files, every
  `.md`/`.txt` file runs in alphabetical order. A missing directory or no stage files exits `2`.
- **Stages.** Stage 0 runs `generate` with its file as the spec. Stage *i* >= 1 runs `improve` on
  the latest passing script with its file as the goal. `--max-iterations`, `--max-calls`,
  `--max-cost` and the other limits apply to **each stage**.
- **Tests ratchet forward.** Each stage's tests are kept in their own file (`test_<stem>.py`,
  then `test_<stem>_01_<name>.py`, `test_<stem>_02_<name>.py`, ...) and **locked** for every later
  stage, which must keep all of them green. A pytest failure therefore names the stage whose
  behavior was broken. The script is written to `-o` and the test files next to it (or into
  `--tests-dir`) after every passing stage, so the last known-good build is always on disk.
- **Checkpoints.** After each passing stage the script and all accumulated tests are saved in
  `<checkpoint-dir>/<stage>/` (default `<output folder>/.jaz-forge-pipeline/<output stem>`,
  `--checkpoint-dir` to change) and `state.json` records each stage's spec SHA-256, status,
  iterations and time.
- **A failing stage stops the run** (exit `1`); `-o` stays at the last passing stage.
  `--write-failed` also saves the failed candidate under `<checkpoint-dir>/<stage>/failed/`.
  `--history-dir DIR` keeps each stage's iteration history in `DIR/<stage>/`.
- **`--resume`** skips the leading stages that passed and whose spec file is unchanged, and
  continues at the first stage that failed or whose file was edited (every stage after it runs
  again), starting from the previous stage's checkpoint. **`--from-stage STAGE`** starts at a
  0-based index (`2`), a file name or prefix (`02-fs-context`), or a number written with a
  leading zero (`02`), from the previous stage's checkpoint (an error if there is none). Without
  either flag a run starts over from stage 0.

From Python: `from jaz.forge import pipeline` gives a `PipelineResult` (`.passed`, `.stages`,
`.files()`); `improve()` accepts `tests={"file.py": source, ...}` to lock several test files.

### Spec review (`--review`)

Passing tests only show the script agrees with its own tests. The test-writing prompts already tell
the model to take expected values from the spec, to assert the safety rules (kept or excluded
items are not deleted, modified or exported into a cleanup script; dry-run, skip and cancel leave
files untouched) and to run against real `tmp_path` directories without monkeypatching away path
or error handling. `--review` (off by default; library `review=True`, or `review=N` for up to N passes) adds one more check: when a
round passes every automated check, one extra model call reads the spec (for `improve`, the goal),
the script and the tests, and answers `PASS` or a bulleted list of concrete semantic bugs (spec
violations, or tests that codify a bug). `PASS` ends the run as usual. Findings become a failed
`review` check, shown as `reviewing against spec` in the progress line, and the next round repairs
the tests (which may have codified the bug) and then the script. The optional count sets how many review passes a
`generate`/`improve` call (each stage in a `pipeline`) may make: bare `--review` is 1 pass,
`--review 3` or `--review=3` is up to 3 (the count must be a whole number of at least 1). A pass that
finds bugs sends the candidate back for repair; once the automated checks pass again, the next
pass reviews that new version, until a review says `PASS` or the passes are used up. When they
are used up and the last review found bugs, the repaired round is accepted when the automated
checks pass, and the summary gets `hint: the N review pass(es) were used up and the last review
found bugs; the final version ... was not reviewed again (raise the --review count ...)`. A word
that follows a bare `--review` and is not a number stays a positional argument, so
`jaz-forge pipeline --review specs/dupfinder -o out.py` works; `--review=N` is always
unambiguous. Every review call counts against `--max-calls`. On the last allowed round findings are kept as an advisory
`review` note and the run still passes. A review that cannot run (call budget used up, LLM
error) or whose reply is not `PASS` or a bullet list is skipped with a `hint:`. Without `--review`
there are no review calls.

#### A separate review model (`--review-model`)

`--review-model MODEL` sends the review calls to another model, and `--review-api-base URL` to
another OpenAI-compatible endpoint (default: the same endpoint as `--api-base`). Both work with
`generate`, `improve` and `pipeline`. The Python API takes a ready backend instead:
`review_llm=` plus an optional `review_model_label=` that names it in the output. Without these
flags the main model reviews, as before.

- `--review-api-base` without `--review-model` is allowed and means the same model at another
  endpoint (for example a second LM Studio on another machine).
- The reviewer is built like the main backend: same `--llm-timeout` and `--max-tokens`, and the
  same key rules. It uses `--api-key` if given, else the provider's environment variable or stored
  key, else the placeholder key when a custom endpoint is used and no real key exists. There is no
  separate review API key flag.
- `--reasoning-effort` is meant for the main model. A different review model gets no
  `reasoning_effort` unless you set `--review-reasoning-effort {low,medium,high,off}`. When the
  reviewer is the main model (only the endpoint differs), it keeps `--reasoning-effort`.
- Review calls go through the same call meter, so they count against `--max-calls` / `--max-cost`.
- If the review model is missing or cannot be loaded (for example a 400 or 404 "model not
  found"), the review is skipped like any other review error: the run keeps its result and the
  summary gets `hint: the spec review by <review model> was skipped: ...`, naming the model.
  Permanent model errors are not retried.
- Which model did each review is shown in the progress line (`reviewing against spec (<model>)`)
  and in the summary (`[reviewed by <model>]`), and saved as `review_model` on that iteration in
  `--history-dir`'s `history.json`. These flags are not part of pipeline checkpoints, so
  `--resume` is not affected by them.

**LM Studio with one model at a time.** When the GPU fits only one model, LM Studio can swap
models by itself: a request that names a model that is not loaded makes it load that model. In
LM Studio's Developer tab, under Server Settings, the docs list these switches: *Just in Time
Model Loading* (load models at request time), *Only Keep Last JIT Loaded Model* (the docs also
call this Auto-Evict: a newly JIT-loaded model first unloads the previous JIT-loaded model, so at
most one JIT-loaded model stays in memory; models loaded by hand are not affected), and *Auto
Unload Unused JIT Models* (idle unload). Keep the first two on, and do not load either model by
hand, because a manually loaded model is not evicted. Then:

```powershell
jaz-forge generate spec.md --model openai/openai/gpt-oss-20b --api-base http://localhost:1234/v1 `
  --mode direct --review --review-model openai/devstral-small
```

(Use the model ids LM Studio shows for your downloaded models.) Each review pass swaps models
twice: once to load the review model for the review, and once to load the main model again for
the next repair or the next round. The first request after a swap waits for the model to load.
Each LLM request may take up to `--llm-timeout` seconds (default 900; `0` uses the provider's
own default), which normally covers a local model load. If a large model loads slowly, raise
`--llm-timeout`. A swap that fails is handled as a skipped review (see above) or, on a main
step, like any other LLM error.


### Rejected requests (HTTP 400)

A `BadRequestError` used to end the run with `llm_error`. Some local servers reject one bad reply
from the model (LM Studio, for example, answers a bare `Error code: 400` when its parser cannot
read a reply) even though the next request works. Such a step is now recorded as a failed
iteration with `(rejected request N of 2 in a row; continuing with the next iteration)`, and the
run continues from its best attempt. The count resets after any step that got an answer. After
three rejected steps in a row the run stops with `llm_error` (`3 rejected requests ... giving
up`). A 400 whose message shows it cannot succeed on retry (context length exceeded, invalid or
unknown model, bad key, content policy) stops at once. The optional `--review` call retries once
after a transient 400, then is skipped with a `hint:`.

### Refusals in direct mode

Some local models occasionally decline a harmless request in prose (`I'm sorry, but I can't
complete that request.`). Such a reply, with no code fence, is a `RefusalError` rather than
"code" that fails the syntax check. The step is retried **once**, within the call budget, with a
short neutral clarification added to the message (this is a benign local software-engineering
and unit-test task for the user's own files; reply with the complete file in one ```python
block). If the retry is refused too, the iteration fails with the `RefusalError`, nothing is taken
from the refusal, and the summary shows `hint: the model refused the request ...`. Short
unfenced prose with no Python in it is a `NoCodeError`; unfenced Python that has a syntax error
is still passed to the syntax check as before.

### Truncated replies (`finish_reason="length"`)

In direct mode, if a reply is cut off by the output token limit (`finish_reason="length"`) before it
holds usable code (empty content, or a code fence opened but cut off before any code), the failed
iteration says so instead of only "no code": `the model's reply was truncated by the max_tokens
limit (finish_reason="length") (output tokens: 10000, reasoning tokens: 9500) before it contained
usable code` (the token counts appear when the backend reports them). The summary then shows
`hint: the model's reply was cut off by the output token limit (finish_reason="length"): raise
--max-tokens (default 10000), or use --reasoning-effort low so fewer tokens go to reasoning`.
Reasoning models spend part of the same limit on reasoning, so a low `--reasoning-effort` can leave
room for the code. Any other `finish_reason` keeps the old message and hint. A reply cut off after
some code is used as before and fails the syntax check.

## Local servers: API keys and strict chat templates

**API key.** The `openai/...` route refuses to send a request without some key, even to a local
server that ignores it. `jaz-forge` picks the key in this order: `--api-key KEY`; then the
provider's exported variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...) or a key stored by the
`jaz` console's `/login`; then, **only when `--api-base` is given** and none of those exists, the
placeholder `local`. Without `--api-base` no placeholder is ever sent, so a missing key for a
hosted provider still fails with the provider's own error.

**Strict chat templates.** Agent mode sends two `user` messages on its first turn (the task,
then the `<return_type>` block). Mistral's chat template, as LM Studio applies it, rejects
that: *conversation roles must alternate user and assistant roles*. JAZ's `LiteLLM` backend now
merges runs of same-role messages before sending (system messages into one leading message,
consecutive plain user or assistant messages joined with a blank line; tool calls and tool
results are left untouched). It is on by default; `LiteLLM(..., normalize_messages=False)`
sends the list exactly as the agent built it. Direct mode sends one system and one user message,
so it never had the problem.

## Live progress

While a run is going, `jaz-forge` shows what it is doing on `stderr`, so a slow model call
(20-120 s) or a check run is visibly underway:

```
/ [2/5] repairing script (after failed pytest) (direct)... 14.2s
```

The line is an ASCII spinner (`| / - \`), the iteration `i/max`, the current step
(`generating script`, `generating tests`, `improving script`, `writing new tests`,
`repairing script (after failed ...)`, `running checks (smoke|pytest|ruff|mypy)`), the mode
and a live timer for the current step. It is redrawn about five times a second and wiped
before each permanent result line.

When a phase finishes (the next phase starts, or the round's result is printed) it is kept as a
permanent line with the time it took, so you can see how long each phase ran:

```
  [1/10] generating script (direct): 14.2s
  [1/10] generating tests (direct): 18.0s
  [1/10] running checks (direct): 0.6s
[1] generate (direct): all checks passed (32.8s: script 14.2s, tests 18.0s, checks 0.6s)
```

The `running checks (...)` sub-steps count as one phase. The round's result line and the final
`status:` summary add the same per-phase breakdown in parentheses.

It is drawn only when `stderr` is a terminal. When output is piped or redirected, the same
finished-phase lines are printed, with no `\r` frames. `--no-progress` (or
`-q`) turns it off. Only plain ASCII is used, so Windows PowerShell with a legacy code page
cannot fail on it.

From Python, pass `on_phase=` to `generate` / `improve`: it receives a
`jaz.forge.PhaseEvent(iteration, max_iterations, mode, label)` whenever the run moves to a
new step.

## Example

[`examples/forge_script.py`](../examples/forge_script.py) generates a word-frequency CLI.
`python examples/forge_script.py --offline` runs it with a scripted stand-in model (no key)
so you can see a failed first attempt and its repair; set `JAZ_FORGE_MODEL` to use a real
one.

## Limitations

- With `--nosandbox` (and in the Python API unless `sandbox="docker"`), isolation is a
  subprocess, not a sandbox; the Docker sandbox needs Docker and covers only the smoke run and
  pytest (see above).
- The checks run on one interpreter; `python_version` is told to the model, not enforced.
  Pass `python=` / run forge under the version you target.
- Allowed dependencies are checked statically from top-level imports; they are not
  installed for you. The interpreter running the checks must already have them.
- A script must be importable without side effects and its smoke run must exit 0 (use
  `--run-arg` or `--no-run` for scripts that need input; argparse scripts are smoke-run
  with `--help`).
- Model-written tests can still be wrong; repairs are told never to weaken a test, and in
  improve mode your locked tests are the real guard.
