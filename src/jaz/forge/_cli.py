"""``jaz-forge``: generate, improve or check a Python script from the command line.

    jaz-forge generate "spec text" -o script.py [--tests-out test_script.py]
    jaz-forge improve script.py [--tests test_script.py] [--goal "..." | --goal-file goal.md]
    jaz-forge check script.py --tests test_script.py
    jaz-forge pipeline specs/ -o script.py [--resume | --from-stage 02-name]

The model comes from ``--model`` or ``$JAZ_FORGE_MODEL``: a LiteLLM route such as
``openai/gpt-5-mini`` or ``anthropic/claude-sonnet-4-5`` (its provider key read from the
usual variable, e.g. ``OPENAI_API_KEY``), or ``copilot:<id>`` for the GitHub Copilot backend.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._forge import DEFAULT_MAX_AGENT_TURNS, generate, improve
from ._pipeline import PipelineResult, StageEvent, pipeline
from ._progress import ProgressDisplay
from ._runner import run_checks
from ._sandbox import DEFAULT_IMAGE, SandboxError, ensure_docker_sandbox
from ._types import Constraints, ForgeResult, Iteration

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..llm import BaseLLM

_WARNING = (
    "note: generated code runs on this machine in a subprocess with a timeout; "
    "this is not a security sandbox."
)

#: Defaults of the command line (Brock's usual settings for slow local models).
DEFAULT_MAX_CALLS = 30
DEFAULT_MAX_ITERATIONS = 10
DEFAULT_LLM_TIMEOUT = 900.0
#: Longest reply the model may write in one request (``--max-tokens``); ``0`` = provider default.
DEFAULT_MAX_TOKENS = 10_000
#: Reasoning effort asked of models that reason (``--reasoning-effort``).
DEFAULT_REASONING_EFFORT = "low"
#: Values ``--reasoning-effort`` accepts; ``off`` sends no ``reasoning_effort`` at all.
REASONING_EFFORTS = ("low", "medium", "high", "off")


#: What the command line does when neither ``--nosandbox`` nor ``--no-sandbox`` is given:
#: run the smoke run and pytest in a Docker container. (The Python API's own default is
#: ``"none"``, for backward compatibility.)
DEFAULT_SANDBOX = "docker"


#: Sent to a local OpenAI-compatible server that needs no key: the ``openai/`` route refuses to
#: send a request without *some* key, even when the server ignores it.
PLACEHOLDER_API_KEY = "local"


def _provider_of(model: str) -> str | None:
    """The LiteLLM provider a model id routes to (``openai/x`` -> ``openai``), or ``None``."""
    try:
        import litellm

        return litellm.get_llm_provider(model=model)[1] or None
    except Exception:  # noqa: BLE001 - unroutable: fall back to the prefix
        return model.split("/", 1)[0] if "/" in model else None


def _real_key_available(model: str) -> bool:
    """Whether a real key exists for ``model``: an exported provider variable LiteLLM reads
    (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ...), or one stored by the console's ``/login``
    in ``~/.jaz/credentials.json``. A placeholder must not be sent in either case: an explicit
    ``api_key`` would take precedence over both."""
    provider = _provider_of(model)
    if not provider:
        return False
    try:
        import litellm

        routed = model if model.startswith(f"{provider}/") else f"{provider}/{model}"
        if litellm.validate_environment(routed).get("keys_in_environment"):
            return True
    except Exception:  # noqa: BLE001 - fall back to the conventional variable name
        if os.environ.get(f"{provider.upper()}_API_KEY"):
            return True
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        return True
    try:
        from ..credentials import resolve_credential

        return bool(resolve_credential(provider))
    except Exception:  # noqa: BLE001 - unreadable store: treat as no stored key
        return False


def _reasoning_effort_problem(model: str, effort: str) -> str | None:
    """Why ``model`` cannot take ``reasoning_effort=effort``, or ``None`` if LiteLLM accepts it.

    LiteLLM refuses the parameter for models that do not reason (``gpt-4o``, older Claude...),
    and the request would fail with ``UnsupportedParamsError``; asking it up front lets the
    CLI leave the parameter out instead.
    """
    try:
        import litellm

        name, provider = litellm.get_llm_provider(model=model)[:2]
        litellm.get_optional_params(
            model=name, custom_llm_provider=provider, reasoning_effort=effort
        )
    except Exception as exc:  # noqa: BLE001 - any refusal means "do not send it"
        text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return text.split(". To drop", 1)[0].removeprefix(
            "litellm.UnsupportedParamsError: "
        )
    return None


def _reviewer_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """``review_llm`` / ``review_model_label`` for a separate review model, else ``{}``."""
    if not (args.review_model or args.review_api_base or args.review_reasoning_effort):
        return {}
    if not args.review:
        print(
            "note: --review-model / --review-api-base / --review-reasoning-effort only "
            "apply with --review; ignored",
            file=sys.stderr,
        )
        return {}
    main_model = args.model or os.environ.get("JAZ_FORGE_MODEL")
    model = args.review_model or main_model
    api_base = args.review_api_base or args.api_base
    effort = args.review_reasoning_effort
    if effort is None:
        # --reasoning-effort is tuned for the main model (gpt-oss / Harmony); a different
        # reviewer gets no reasoning_effort unless one is asked for explicitly.
        effort = args.reasoning_effort if model == main_model else "off"
    llm = _build_llm(
        model, api_base, args.llm_timeout, args.api_key, args.max_tokens, effort
    )
    label = model
    if args.review_api_base and args.review_api_base != args.api_base:
        label = f"{model} @ {args.review_api_base}"
    return {"review_llm": llm, "review_model_label": label}


def _build_llm(
    model: str | None,
    api_base: str | None,
    llm_timeout: float | None = None,
    api_key: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> BaseLLM:
    model = model or os.environ.get("JAZ_FORGE_MODEL")
    if not model:
        raise SystemExit(
            "jaz-forge: no model. Pass --model (e.g. --model openai/gpt-5-mini) or set "
            "JAZ_FORGE_MODEL, and export that provider's API key (e.g. OPENAI_API_KEY)."
        )
    if model.startswith("copilot:"):
        from ..llm import GitHubCopilotLLM

        # The Copilot runtime builds the request body itself and rejects ``max_tokens``
        # (and the timeout), so the flag cannot apply here.
        if max_tokens:
            print(
                "note: --max-tokens is not supported by the Copilot backend; ignored",
                file=sys.stderr,
            )
        copilot_params: dict[str, Any] = {}
        if reasoning_effort and reasoning_effort != "off":
            copilot_params["reasoning_effort"] = reasoning_effort
        return GitHubCopilotLLM(model=model.removeprefix("copilot:"), **copilot_params)
    from ..llm import LiteLLM

    params: dict[str, Any] = {}
    if api_base:
        params["api_base"] = api_base
    if llm_timeout:
        params["timeout"] = llm_timeout
    if max_tokens:
        params["max_tokens"] = max_tokens
    if reasoning_effort and reasoning_effort != "off":
        problem = _reasoning_effort_problem(model, reasoning_effort)
        if problem is None:
            params["reasoning_effort"] = reasoning_effort
        else:
            print(
                f"note: --reasoning-effort {reasoning_effort} is not sent: {model} does not "
                f"accept it ({problem})",
                file=sys.stderr,
            )
    if api_key:
        params["api_key"] = api_key
    elif api_base and not _real_key_available(model):
        # Only for a custom endpoint, and only when nothing else supplies a key.
        params["api_key"] = PLACEHOLDER_API_KEY
    return LiteLLM(model=model, **params)


def _split_review_count(argv: list[str]) -> list[str]:
    """Let ``--review`` be followed by a positional argument.

    ``--review`` takes an optional count (``nargs="?"``), and argparse would swallow the next
    word as that count: ``pipeline --review specs`` would fail on ``specs``. When the word
    after a bare ``--review`` is not a whole number, rewrite it as ``--review=1`` so the word
    stays a positional. A number (even a bad one such as ``0``) is still the count, and
    ``--review=N`` is untouched.
    """
    out: list[str] = []
    for i, arg in enumerate(argv):
        if arg == "--review" and i + 1 < len(argv):
            nxt = argv[i + 1]
            try:
                int(nxt)
            except ValueError:
                if not nxt.startswith("-"):
                    out.extend(["--review", "1"])
                    continue
        out.append(arg)
    return out


def _passes_arg(text: str) -> int:
    """The optional count of ``--review``: a whole number, at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--review count must be a whole number, got {text!r}"
        ) from None
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"--review count must be at least 1, got {value}"
        )
    return value


def _turns_arg(text: str) -> int:
    """``--max-turns`` / ``--repl-iterations``: a whole number, 0 or more (0 = unlimited)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--max-turns must be a whole number, got {text!r}"
        ) from None
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"--max-turns must be 0 or more (0 = unlimited), got {value}"
        )
    return value


def _max_tokens_arg(text: str) -> int:
    """``--max-tokens``: a whole number, 0 or more (0 = unlimited)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--max-tokens must be a whole number, got {text!r}"
        ) from None
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"--max-tokens must be 0 or more (0 = unlimited), got {value}"
        )
    return value


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        help="LiteLLM route (openai/gpt-5-mini) or copilot:<id>; "
        "default $JAZ_FORGE_MODEL",
    )
    p.add_argument("--api-base", help="base URL for an OpenAI-compatible/local server")
    p.add_argument(
        "--api-key",
        help="API key for the model provider (default: the provider's environment variable, "
        "then the key stored by the jaz console's /login). With --api-base and no key "
        "anywhere, a placeholder is sent so local servers work without one",
    )
    p.add_argument(
        "--python-version", help="target Python version told to the model, e.g. 3.12"
    )
    p.add_argument(
        "--allow-dep",
        action="append",
        default=None,
        metavar="DIST",
        help="third-party distribution the script may import (repeatable)",
    )
    p.add_argument(
        "--stdlib-only",
        action="store_true",
        help="allow no third-party imports (checked)",
    )
    p.add_argument(
        "--run-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="argument for the smoke run `python script.py ARG...` (repeatable)",
    )
    p.add_argument("--notes", default="", help="other requirements, in plain words")
    p.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
        help="reasoning effort for models that reason: low, medium, high (default low), "
        "or off to send no reasoning_effort at all. Models that do not reason ignore it "
        "(with a note)",
    )
    p.add_argument(
        "--max-tokens",
        type=_max_tokens_arg,
        default=DEFAULT_MAX_TOKENS,
        metavar="N",
        help="longest reply the model may write per request (default 10000; 0 = the "
        "provider's own default). Not supported by the Copilot backend",
    )
    p.add_argument(
        "--mode",
        choices=["auto", "agent", "direct"],
        default="auto",
        help="how the model is driven: agent = a JAZ invoke per step; direct = one plain "
        "chat completion per step with the file taken from a fenced code block (for "
        "small/local models); auto (default) = direct for --api-base and "
        "ollama/lm_studio/hosted_vllm routes, agent otherwise, falling back to direct if "
        "the agent REPL fails",
    )
    p.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_LLM_TIMEOUT,
        metavar="SECONDS",
        help="timeout of each LLM request, in seconds (default 900; 0 = the provider's own "
        "default). Useful with slow local models",
    )
    p.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help="generate/repair rounds per stage (default 10). Each round makes at least one "
        "LLM call, and in agent mode up to --repl-iterations calls per step, so this is "
        "only reachable if --max-calls is large enough",
    )
    p.add_argument(
        "--max-turns",
        "--repl-iterations",
        dest="max_turns",
        type=_turns_arg,
        default=DEFAULT_MAX_AGENT_TURNS,
        metavar="N",
        help="max REPL turns (agent iterations) the agent may take in one model step, "
        f"e.g. writing or repairing a file (default {DEFAULT_MAX_AGENT_TURNS}; 0 = unlimited). "
        "Agent mode only, including the agent path of --mode auto: it has no effect in "
        "--mode direct, where each step is one chat completion. Every turn is an LLM call "
        "and counts against --max-calls",
    )
    p.add_argument(
        "--max-cost", type=float, default=None, help="USD budget for the whole run"
    )
    p.add_argument(
        "--max-calls",
        type=int,
        default=DEFAULT_MAX_CALLS,
        help="LLM-call budget (default 30; 0 = unlimited), counted PER STAGE in a pipeline "
        "(every stage gets its own). Every agent REPL turn and every review is one call; "
        "to be sure it cannot end the run first use about --max-iterations x 2 x "
        "--repl-iterations plus the --review count",
    )
    p.add_argument("--timeout", type=float, default=60.0, help="seconds per subprocess")
    p.add_argument(
        "--no-run", action="store_true", help="skip the smoke run of the script"
    )
    p.add_argument("--no-lint", action="store_true", help="skip ruff")
    p.add_argument(
        "--strict-lint",
        action="store_true",
        help="fail the round on any ruff finding (default: lint is advisory, only real "
        "errors such as undefined names fail)",
    )
    p.add_argument(
        "--typecheck", action="store_true", help="also run mypy if installed"
    )
    p.add_argument(
        "--self-check",
        action="store_true",
        help="let the agent run the checks itself inside a step",
    )
    p.add_argument(
        "--history-dir", help="write every iteration's files and report here"
    )
    p.add_argument(
        "--write-failed",
        action="store_true",
        help="write the last candidate even if its checks failed",
    )
    p.add_argument(
        "--nosandbox",
        "--no-sandbox",
        dest="sandbox",
        action="store_const",
        const="none",
        default=DEFAULT_SANDBOX,
        help="do not use the Docker sandbox: run generated code on this machine in a "
        "subprocess, as before (by default the smoke run and pytest run in a --network=none "
        "container)",
    )
    p.add_argument(
        "--sandbox-image",
        metavar="IMAGE",
        help=f"Docker image for the sandbox (default {DEFAULT_IMAGE}, built on first use; "
        "a custom image needs python and pytest, and any packages the script uses)",
    )
    p.add_argument(
        "--review",
        nargs="?",
        const=1,
        default=None,
        type=_passes_arg,
        metavar="N",
        help="after a round passes every check, ask the model to audit the script and "
        "tests against the spec for concrete semantic bugs (kept files deleted, dry-run that "
        "still changes files, ...); findings are repaired like a failed check. Bare --review "
        "is 1 pass, --review N (or --review=N) up to N passes. After a review finds bugs and "
        "the repair passes the automated checks again, the next pass reviews that new "
        "version, until a review passes or the passes are used up. --review may come before "
        "the positional arguments: a word after a bare --review that is not a number is "
        "left as the positional",
    )
    p.add_argument(
        "--review-model",
        metavar="MODEL",
        help="model that does the --review spec audit, if different from --model (e.g. "
        "another model served by the same LM Studio). Default: --model",
    )
    p.add_argument(
        "--review-api-base",
        metavar="URL",
        help="OpenAI-compatible endpoint of --review-model (default: --api-base). Without "
        "--review-model it means the same model at another endpoint",
    )
    p.add_argument(
        "--review-reasoning-effort",
        choices=REASONING_EFFORTS,
        default=None,
        help="reasoning_effort sent to the review model. Default: --reasoning-effort when "
        "the reviewer is the main model, none when it is a different model",
    )
    p.add_argument(
        "--no-security-check",
        action="store_true",
        help="skip the security check (ruff's S / bandit rules on the script; on by default)",
    )
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="do not show the live progress line (it is only drawn when stderr is a terminal)",
    )


def _prepare_sandbox(args: argparse.Namespace) -> None:
    """Print the sandbox note; with Docker, check it works *before* any model call."""
    if args.sandbox != "docker":
        print(_WARNING, file=sys.stderr)
        return
    try:
        image = ensure_docker_sandbox(
            args.sandbox_image, status=lambda msg: print(msg, file=sys.stderr)
        )
    except SandboxError as exc:
        raise SystemExit(f"jaz-forge: {exc}") from exc
    args.sandbox_image = image
    print(f"sandbox: docker ({image}, network=none)", file=sys.stderr)


def _constraints(args: argparse.Namespace) -> Constraints:
    deps: tuple[str, ...] | None = (
        () if args.stdlib_only else (tuple(args.allow_dep) if args.allow_dep else None)
    )
    return Constraints(
        python_version=args.python_version,
        allowed_dependencies=deps,
        smoke_args=tuple(args.run_arg) if args.run_arg else None,
        notes=args.notes,
    )


def _progress(quiet: bool, display: ProgressDisplay | None = None):
    def show(it: Iteration) -> None:
        if quiet:
            return
        if it.error:
            line = "error: " + it.error.splitlines()[-1]
        elif it.report is not None and it.report.passed:
            line = "all checks passed"
        elif it.report is not None:
            line = "failed: " + ", ".join(c.name for c in it.report.failed)
        else:
            line = "no candidate"
        text = f"[{it.index}] {it.phase} ({it.mode}): {line} ({it.timing()})"
        if display is not None:
            display.finish_iteration()
            display.print(text)
        else:
            print(text, file=sys.stderr)

    return show


def _write(path: Path, source: str, *, backup: bool) -> None:
    # Missing parent directories of ``-o``/``--tests-out`` are created, not an error.
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists() and path.read_text(encoding="utf-8") != source:
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    path.write_text(source, encoding="utf-8")
    print(f"wrote {path}", file=sys.stderr)


def _report(result: ForgeResult, args: argparse.Namespace) -> None:
    if args.history_dir:
        print(f"history: {result.save_history(args.history_dir)}", file=sys.stderr)
    print(result.summary(), file=sys.stderr)
    if result.repl_warnings:
        print(
            f"({len(result.repl_warnings)} SyntaxWarning(s) from the model's REPL code "
            "were suppressed)",
            file=sys.stderr,
        )
    last = next((it for it in reversed(result.iterations) if it.report), None)
    if not result.passed and last is not None and not args.quiet:
        print("\nlast report:\n" + str(last.report), file=sys.stderr)


def _common_kwargs(
    args: argparse.Namespace, llm: BaseLLM, display: ProgressDisplay | None = None
) -> dict:
    return {
        "constraints": _constraints(args),
        "mode": args.mode,
        "llm": llm,
        "max_iterations": args.max_iterations,
        "max_agent_turns": args.max_turns or None,
        "cost_budget": args.max_cost,
        # 0 means unlimited; the parser default is DEFAULT_MAX_CALLS.
        "calls_budget": args.max_calls or None,
        "timeout": args.timeout,
        "run_script": not args.no_run,
        "lint": not args.no_lint,
        "strict_lint": args.strict_lint,
        "typecheck": args.typecheck,
        "self_check": args.self_check,
        "sandbox": args.sandbox,
        "sandbox_image": args.sandbox_image,
        "security_check": not args.no_security_check,
        "review": args.review if args.review is not None else False,
        **_reviewer_kwargs(args),
        "on_iteration": _progress(args.quiet, display),
        "on_phase": display.update if display is not None else None,
    }


def _cmd_generate(args: argparse.Namespace, llm: BaseLLM | None) -> int:
    spec = (
        Path(args.spec_file).read_text(encoding="utf-8")
        if args.spec_file
        else args.spec
    )
    if not spec:
        raise SystemExit("jaz-forge generate: give a spec, or --spec-file")
    out = Path(args.output)
    if out.is_dir():
        raise SystemExit(
            f"jaz-forge generate: -o {out} is a directory; give a file path"
        )
    tests_target = Path(args.tests_out) if args.tests_out else None
    if tests_target is not None and tests_target.is_dir():
        raise SystemExit(
            f"jaz-forge generate: --tests-out {tests_target} is a directory; give a file path"
        )
    _prepare_sandbox(args)
    llm = llm or _build_llm(
        args.model,
        args.api_base,
        args.llm_timeout,
        args.api_key,
        args.max_tokens,
        args.reasoning_effort,
    )
    display = ProgressDisplay(enabled=not (args.no_progress or args.quiet))
    display.start()
    try:
        result = generate(
            spec, script_name=out.name, **_common_kwargs(args, llm, display)
        )
        display.stop()
        _report(result, args)
    finally:
        display.stop()
    if result.candidate is not None and (result.passed or args.write_failed):
        _write(out, result.candidate.script, backup=True)
        tests_out = (
            Path(args.tests_out) if args.tests_out else out.with_name(result.tests_name)
        )
        _write(tests_out, result.candidate.tests, backup=True)
    return 0 if result.passed else 1


DEFAULT_GOAL = (
    "Refactor for clarity, robustness and maintainability without changing behavior."
)


def _resolve_goal(args: argparse.Namespace) -> str:
    """The improvement goal: ``--goal-file`` text, else ``--goal``, else the default.

    ``--goal`` and ``--goal-file`` together, or an empty ``--goal-file``, is an error.
    """
    if args.goal is not None and args.goal_file:
        raise SystemExit(
            "jaz-forge improve: give either --goal or --goal-file, not both"
        )
    if args.goal_file:
        try:
            text = Path(args.goal_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise SystemExit(
                f"jaz-forge improve: cannot read --goal-file {args.goal_file}: {exc}"
            ) from exc
        if not text.strip():
            raise SystemExit(
                f"jaz-forge improve: --goal-file {args.goal_file} is empty"
            )
        return text
    return args.goal if args.goal is not None else DEFAULT_GOAL


def _cmd_improve(args: argparse.Namespace, llm: BaseLLM | None) -> int:
    goal = _resolve_goal(args)
    src = Path(args.script)
    script = src.read_text(encoding="utf-8")
    tests_path = Path(args.tests) if args.tests else None
    tests = tests_path.read_text(encoding="utf-8") if tests_path else None
    out = Path(args.output) if args.output else src
    if out.name != src.name:
        raise SystemExit(
            "jaz-forge improve: -o must keep the script's file name "
            "(the tests import it by module name); use another directory"
        )
    if out.is_dir():
        raise SystemExit(
            f"jaz-forge improve: -o {out} is a directory; give the path of the output file"
        )
    _prepare_sandbox(args)
    llm = llm or _build_llm(
        args.model,
        args.api_base,
        args.llm_timeout,
        args.api_key,
        args.max_tokens,
        args.reasoning_effort,
    )
    display = ProgressDisplay(enabled=not (args.no_progress or args.quiet))
    display.start()
    try:
        result = improve(
            script,
            tests,
            goal=goal,
            script_name=src.name,
            tests_name=tests_path.name if tests_path else None,
            **_common_kwargs(args, llm, display),
        )
        display.stop()
        _report(result, args)
    finally:
        display.stop()
    if result.candidate is not None and (result.passed or args.write_failed):
        for name, source in result.files().items():
            _write(out.parent / name, source, backup=True)
    return 0 if result.passed else 1


def _cmd_check(args: argparse.Namespace, llm: BaseLLM | None) -> int:
    src = Path(args.script)
    tests_path = (
        Path(args.tests) if args.tests else src.with_name(f"test_{src.stem}.py")
    )
    _prepare_sandbox(args)
    report = run_checks(
        src.read_text(encoding="utf-8"),
        tests_path.read_text(encoding="utf-8"),
        script_name=src.name,
        tests_name=tests_path.name,
        constraints=_constraints(args),
        timeout=args.timeout,
        run_script=not args.no_run,
        lint=not args.no_lint,
        strict_lint=args.strict_lint,
        typecheck=args.typecheck,
        sandbox=args.sandbox,
        sandbox_image=args.sandbox_image,
        security_check=not args.no_security_check,
    )
    print(report)
    return 0 if report.passed else 1


def _stage_printer(args: argparse.Namespace, display: ProgressDisplay | None):
    def say(text: str) -> None:
        if display is not None:
            display.finish_iteration()
            display.print(text)
        else:
            print(text, file=sys.stderr)

    def show(ev: StageEvent) -> None:
        if args.quiet:
            return
        label = f"[{ev.index + 1}/{ev.total}] {ev.name}"
        r = ev.result
        if ev.kind == "start":
            say(f"=== {label} ({ev.stage_kind}) ===")
        elif ev.kind == "skipped":
            say(f"=== {label}: skipped (passed earlier, spec unchanged) ===")
        elif r is not None:
            word = "passed" if ev.kind == "passed" else "FAILED"
            say(
                f"--- {label} {word} in {r.elapsed_s:.1f}s "
                f"({r.iterations} iteration(s)) ---"
            )

    return show


def _report_pipeline(result: PipelineResult, args: argparse.Namespace) -> None:
    print("\n" + result.summary(), file=sys.stderr)
    failed = result.failed_stage
    if failed is not None and failed.result is not None:
        print(
            f"\nstage {failed.name} failed:\n{failed.result.summary()}",
            file=sys.stderr,
        )
        last = next(
            (it for it in reversed(failed.result.iterations) if it.report), None
        )
        if last is not None and not args.quiet:
            print("\nlast report:\n" + str(last.report), file=sys.stderr)
        print(
            "\nfix the stage file (or raise the limits) and run again with --resume; "
            "the output stays at the last passing stage"
            + (
                ""
                if args.write_failed
                else " (--write-failed keeps the failed candidate)"
            ),
            file=sys.stderr,
        )


def _cmd_pipeline(args: argparse.Namespace, llm: BaseLLM | None) -> int:
    out = Path(args.output)
    if out.is_dir():
        raise SystemExit(
            f"jaz-forge pipeline: -o {out} is a directory; give a file path"
        )
    if args.resume and args.from_stage is not None:
        print(
            "jaz-forge pipeline: --resume and --from-stage cannot be used together",
            file=sys.stderr,
        )
        return 2
    from ._pipeline import discover_stages

    try:  # fail on a bad spec directory before anything slow (Docker, the model)
        discover_stages(args.spec_dir)
    except ValueError as exc:
        print(f"jaz-forge pipeline: {exc}", file=sys.stderr)
        return 2
    _prepare_sandbox(args)
    llm = llm or _build_llm(
        args.model,
        args.api_base,
        args.llm_timeout,
        args.api_key,
        args.max_tokens,
        args.reasoning_effort,
    )
    display = ProgressDisplay(enabled=not (args.no_progress or args.quiet))
    display.start()
    try:
        kwargs = _common_kwargs(args, llm, display)
        try:
            result = pipeline(
                args.spec_dir,
                out,
                tests_dir=args.tests_dir,
                checkpoint_dir=args.checkpoint_dir,
                resume=args.resume,
                from_stage=args.from_stage,
                history_dir=args.history_dir,
                write_failed=args.write_failed,
                on_stage=_stage_printer(args, display),
                **kwargs,
            )
        except ValueError as exc:
            display.stop()
            print(f"jaz-forge pipeline: {exc}", file=sys.stderr)
            return 2
        display.stop()
        _report_pipeline(result, args)
    finally:
        display.stop()
    return 0 if result.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jaz-forge",
        description="Generate, test and improve complete Python scripts with JAZ.",
        epilog="By default the smoke run and pytest run in a Docker container with no network "
        "(--sandbox-image to change the image). With --nosandbox: " + _WARNING,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser(
        "generate", help="write a script + tests from a spec, iterate to green"
    )
    g.add_argument("spec", nargs="?", help="what the script should do")
    g.add_argument("--spec-file", help="read the spec from a file instead")
    g.add_argument(
        "-o", "--output", default="script.py", help="script path (default script.py)"
    )
    g.add_argument(
        "--tests-out", help="tests path (default test_<stem>.py beside the script)"
    )
    _add_common(g)
    g.set_defaults(func=_cmd_generate)

    i = sub.add_parser(
        "improve", help="refactor/extend a script while its tests stay green"
    )
    i.add_argument("script")
    i.add_argument(
        "--tests",
        help="existing pytest file to keep green (locked); if omitted, "
        "characterization tests are generated first",
    )
    i.add_argument(
        "--goal",
        default=None,
        help="what to improve or add (default: refactor for clarity, robustness and "
        "maintainability without changing behavior)",
    )
    i.add_argument(
        "--goal-file",
        metavar="FILE",
        help="read the goal from a text/Markdown file instead of --goal",
    )
    i.add_argument(
        "-o", "--output", help="where to write (default: in place, with .bak backups)"
    )
    _add_common(i)
    i.set_defaults(func=_cmd_improve)

    p = sub.add_parser(
        "pipeline",
        help="build a script stage by stage from a folder of spec files "
        "(00-* generate, 01-*, 02-*... improve), with tests ratcheted and checkpoints",
    )
    p.add_argument(
        "spec_dir",
        help="folder of stage files: 00-core.md, 01-next.md, ... (.md/.txt, README ignored)",
    )
    p.add_argument("-o", "--output", required=True, help="script path to write")
    p.add_argument(
        "--tests-dir",
        help="where to write the test files (default: next to the script)",
    )
    p.add_argument(
        "--checkpoint-dir",
        help="checkpoints and state.json (default: "
        "<output folder>/.jaz-forge-pipeline/<output stem>)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue a previous run: skip leading stages that passed and whose spec "
        "file is unchanged",
    )
    p.add_argument(
        "--from-stage",
        metavar="STAGE",
        help="start at this stage (0-based index, file name or prefix such as 02), from the "
        "previous stage's checkpoint",
    )
    _add_common(p)
    p.set_defaults(func=_cmd_pipeline)

    c = sub.add_parser("check", help="run the checks only (no LLM)")
    c.add_argument("script")
    c.add_argument(
        "--tests", help="pytest file (default test_<stem>.py beside the script)"
    )
    _add_common(c)
    c.set_defaults(func=_cmd_check)
    return parser


def budget_warnings(args: argparse.Namespace) -> list[str]:
    """Warnings for limits that contradict each other (agent mode; empty when consistent).

    `--max-calls` is a budget per stage and every REPL turn of an agent step is one call, so a
    high `--max-iterations` is unreachable on a small call budget: the run would stop on the
    budget long before the iteration limit.
    """
    if getattr(args, "mode", "auto") == "direct":
        return []
    calls = getattr(args, "max_calls", 0)
    iterations = getattr(args, "max_iterations", 0)
    turns = getattr(args, "max_turns", 0)
    if not calls or not iterations:
        return []
    out = []
    if calls < iterations:
        out.append(
            f"--max-iterations {iterations} cannot be reached: --max-calls {calls} allows "
            f"at most {calls} LLM calls per stage and an iteration needs at least one "
            "(usually two or more); the stage will stop on the call budget. Raise "
            "--max-calls or lower --max-iterations."
        )
    elif turns and iterations > DEFAULT_MAX_ITERATIONS:
        review = getattr(args, "review", None)
        reviews = review if isinstance(review, int) and review > 0 else 0
        worst = iterations * 2 * turns + reviews
        if calls < worst:
            out.append(
                f"--max-calls {calls} can run out before --max-iterations {iterations}: "
                f"a stuck agent step uses up to --repl-iterations {turns} calls and an "
                f"iteration can have two steps (script and tests), so {iterations} "
                f"iterations can need up to {worst} calls (--max-calls is counted per stage). "
                f"Use --max-calls {worst}, or accept that the budget may end the run first."
            )
    return out


def main(argv: Sequence[str] | None = None, *, llm: BaseLLM | None = None) -> int:
    """Entry point. ``llm`` overrides ``--model`` (used by tests to pass a mock)."""
    args = build_parser().parse_args(
        None if argv is None else _split_review_count(list(argv))
    )
    if getattr(args, "func", None) is not None and hasattr(args, "max_calls"):
        for text in budget_warnings(args):
            print(f"warning: {text}", file=sys.stderr)
    return args.func(args, llm)
