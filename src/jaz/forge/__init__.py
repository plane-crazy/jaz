"""``jaz.forge`` — generate, test and improve complete Python scripts with JAZ.

A small workflow built on JAZ's own primitives (``invoke``, ``ReturnType``, ``scope``,
``BudgetPool``, ``IterationLimit``): the model writes a script and pytest tests from a
natural-language spec, the scripts are run, and failures, tracebacks and lint results go
back to the model until everything passes or a limit is reached::

    import jaz
    from jaz.forge import Constraints, generate
    from jaz.llm import LiteLLM

    jaz.configure(llm=LiteLLM(model="openai/gpt-5-mini"))
    result = generate(
        "A CLI that counts word frequencies in a text file and prints the top N",
        constraints=Constraints(python_version="3.12", allowed_dependencies=[]),
        max_iterations=10,
        cost_budget=1.00,
    )
    print(result.summary())
    for name, source in result.files().items():
        open(name, "w").write(source)

``improve(script, tests, goal=...)`` refactors or extends an existing script while its tests
stay green, and ``run_checks(script, tests)`` is the harness alone, with no LLM.

``pipeline(spec_dir, output)`` builds a script in stages from a folder of spec files
(``generate`` for the first, ``improve`` for each next one), keeping every stage's tests locked
for the stages after it and checkpointing each passing stage so a run can be resumed.

There is also a command line, ``jaz-forge`` (or ``python -m jaz.forge``).

.. warning::
   By default the library runs generated code **on your machine**, as you, in a subprocess
   with a timeout and a scrubbed environment in a temporary directory. That is process
   isolation, not a security sandbox: the code can read your files and use the network. Pass
   ``sandbox="docker"`` to ``generate`` / ``improve`` / ``run_checks`` to run the smoke run and
   pytest in a hardened, network-less container instead (the ``jaz-forge`` command does this
   by default; ``--nosandbox`` turns it off). Otherwise read what the model wrote, or run
   forge inside a container or VM.
"""

from ._forge import DEFAULT_MAX_CALLS, generate, improve, write_script, write_tests
from ._pipeline import (
    PipelineResult,
    StageEvent,
    StageResult,
    discover_stages,
    pipeline,
)
from ._runner import run_checks, scrubbed_env
from ._sandbox import SandboxError, ensure_docker_sandbox
from ._types import (
    Candidate,
    CheckResult,
    Constraints,
    ForgeResult,
    Iteration,
    PhaseEvent,
    RunReport,
)

__all__ = [
    "DEFAULT_MAX_CALLS",
    "Candidate",
    "CheckResult",
    "Constraints",
    "ForgeResult",
    "Iteration",
    "PhaseEvent",
    "PipelineResult",
    "RunReport",
    "SandboxError",
    "StageEvent",
    "StageResult",
    "discover_stages",
    "ensure_docker_sandbox",
    "generate",
    "improve",
    "pipeline",
    "run_checks",
    "scrubbed_env",
    "write_script",
    "write_tests",
]
