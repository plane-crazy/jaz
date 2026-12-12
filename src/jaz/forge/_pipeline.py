"""``jaz-forge pipeline``: build a script stage by stage from a directory of spec files.

A *spec directory* holds one Markdown or text file per stage::

    specs/
      00-core.md        # stage 0: the original spec        -> generate()
      01-fs-context.md  # stage 1: what to add or change    -> improve()
      02-reports.md     # stage 2: ...                      -> improve()

Stage 0 runs :func:`~jaz.forge.generate` with its file as the spec. Every later stage runs
:func:`~jaz.forge.improve` on the latest passing script, with its file as the goal.

**Tests ratchet forward.** The tests a stage produces are kept, in their own file, and *locked*
for every later stage: stage 2 is only accepted if the script passes the stage 0 tests, the
stage 1 tests *and* its own. The files are ``test_<stem>.py`` (stage 0) and
``test_<stem>_01_<slug>.py``, ``test_<stem>_02_<slug>.py``, ... (later stages), so a pytest
failure names the stage that was broken.

**Every passing stage is checkpointed** under ``<checkpoint_dir>/<stage>/`` (the script and all
accumulated tests) and recorded in ``<checkpoint_dir>/state.json`` (stage, spec SHA-256, status,
iterations, time). The output script and tests are updated after every passing stage, so the
last known-good build is always on disk, and a run can be resumed (``resume=True``) or started
at any stage (``from_stage=...``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ._forge import generate, has_pytest_tests, improve

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._types import ForgeResult

STATE_FILE = "state.json"
STATE_VERSION = 1
_NUMBERED = re.compile(r"^(\d+)[-_].*\.(md|txt)$", re.IGNORECASE)
_PREFIX = re.compile(r"^\d+[-_]")
_README = {"readme.md", "readme.txt"}

StageStatus = Literal["passed", "failed", "skipped"]


def discover_stages(spec_dir: str | Path) -> list[Path]:
    """The stage files of ``spec_dir``, in execution order.

    ``.md`` and ``.txt`` files, ignoring hidden files and ``README.md``. Files named
    ``<number>-<anything>`` (or ``<number>_...``) are the stages, ordered by the number and then
    the name (``00-``, ``01-``, ``10-``); other files are then ignored. If no file is numbered,
    every ``.md``/``.txt`` file is a stage, in alphabetical order.

    Raises:
        ValueError: ``spec_dir`` is missing, not a directory, or has no stage files.
    """
    root = Path(spec_dir)
    if not root.exists():
        raise ValueError(f"spec directory {root} does not exist")
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    files = [
        p
        for p in root.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in {".md", ".txt"}
        and p.name.lower() not in _README
    ]
    numbered = [p for p in files if _NUMBERED.match(p.name)]
    if numbered:
        numbered.sort(key=lambda p: (int(_NUMBERED.match(p.name).group(1)), p.name))  # type: ignore[union-attr]
        return numbered
    if not files:
        raise ValueError(f"no stage files (.md or .txt) found in {root}")
    return sorted(files, key=lambda p: p.name)


def resolve_stage(stages: list[Path], spec: str | int) -> int:
    """The 0-based index of the stage ``spec`` names: an index (``2``), a file name
    (``02-fs-context.md``), its stem (``02-fs-context``), a unique prefix of it, or the
    stage's number written with a leading zero (``02``)."""
    text = str(spec).strip()
    if not text:
        raise ValueError("--from-stage needs a stage index or name")
    if text.isdigit():
        number = int(text)
        if text.startswith("0") and len(text) > 1:
            for i, p in enumerate(stages):
                m = _NUMBERED.match(p.name)
                if m and int(m.group(1)) == number:
                    return i
        if number < len(stages):
            return number
        raise ValueError(
            f"stage {text} is out of range: there are {len(stages)} stage(s), "
            f"numbered 0 to {len(stages) - 1}"
        )
    for i, p in enumerate(stages):
        if text in (p.name, p.stem):
            return i
    matches = [i for i, p in enumerate(stages) if p.stem.startswith(text)]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(p.name for p in stages)
    if matches:
        raise ValueError(f"stage {text!r} is ambiguous; stages: {names}")
    raise ValueError(f"no stage matches {text!r}; stages: {names}")


@dataclass
class StageResult:
    """What happened in one stage."""

    index: int
    name: str
    kind: Literal["generate", "improve"]
    status: StageStatus
    spec_sha256: str = ""
    iterations: int = 0
    elapsed_s: float = 0.0
    #: The test files locked after this stage (``{file name: source}``), when it passed.
    tests: dict[str, str] = field(default_factory=dict)
    #: The test file this stage added (``""`` if none).
    new_tests: str = ""
    #: Where this stage's checkpoint is, when it passed.
    checkpoint: Path | None = None
    #: The underlying run (``None`` for a stage skipped on resume).
    result: ForgeResult | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status in ("passed", "skipped")


@dataclass
class StageEvent:
    """Sent to ``on_stage`` as the pipeline moves: ``kind`` is ``"start"``, ``"skipped"``,
    ``"passed"`` or ``"failed"``; ``result`` is set except for ``"start"``."""

    kind: Literal["start", "skipped", "passed", "failed"]
    index: int
    total: int
    name: str
    stage_kind: Literal["generate", "improve"]
    result: StageResult | None = None


@dataclass
class PipelineResult:
    """The outcome of :func:`pipeline`."""

    stages: list[StageResult]
    #: Every stage of the spec directory, in order (some may not have run).
    stage_names: list[str]
    script_name: str
    #: The latest passing script (``None`` if stage 0 did not pass).
    script: str | None = None
    #: All accumulated locked test files, ``{file name: source}``.
    tests: dict[str, str] = field(default_factory=dict)
    checkpoint_dir: Path | None = None
    output: Path | None = None
    elapsed_s: float = 0.0

    @property
    def failed_stage(self) -> StageResult | None:
        return next((s for s in self.stages if s.status == "failed"), None)

    @property
    def passed(self) -> bool:
        return (
            len(self.stages) == len(self.stage_names)
            and bool(self.stages)
            and all(s.passed for s in self.stages)
        )

    def files(self) -> dict[str, str]:
        """The last known-good build, ``{file name: source}``: script and all tests."""
        if self.script is None:
            return {}
        return {self.script_name: self.script, **self.tests}

    def summary(self) -> str:
        total = len(self.stage_names)
        done = sum(s.passed for s in self.stages)
        verdict = "passed" if self.passed else "FAILED"
        lines = [
            f"pipeline: {verdict} ({done}/{total} stage(s) ok, {_fmt(self.elapsed_s)})"
        ]
        for s in self.stages:
            extra = "resumed from checkpoint" if s.status == "skipped" else ""
            if s.status != "skipped":
                extra = f"{s.iterations} iteration(s), {_fmt(s.elapsed_s)}"
            lines.append(
                f"  [{s.index + 1}/{total}] {s.name} ({s.kind}): {s.status.upper()}"
                + (f" - {extra}" if extra else "")
                + (f" - {s.error}" if s.error else "")
            )
        for i in range(len(self.stages), total):
            lines.append(f"  [{i + 1}/{total}] {self.stage_names[i]}: not run")
        if self.output is not None:
            lines.append(f"output: {self.output}")
        if self.checkpoint_dir is not None:
            lines.append(f"checkpoints: {self.checkpoint_dir}")
        return "\n".join(lines)


def _fmt(seconds: float) -> str:
    return f"{seconds:.1f}s"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dir_name(path: Path) -> str:
    """The checkpoint folder of a stage: its file stem, made filesystem-safe."""
    return re.sub(r"[^0-9A-Za-z._-]+", "_", path.stem).strip("_") or "stage"


def _slug(path: Path) -> str:
    """``01-fs-context.md`` -> ``fs_context`` (for test file names)."""
    base = _PREFIX.sub("", path.stem)
    return re.sub(r"[^0-9A-Za-z]+", "_", base).strip("_").lower() or "stage"


def _tests_name(script_name: str, index: int, path: Path) -> str:
    stem = Path(script_name).stem
    if index == 0:
        return f"test_{stem}.py"
    return f"test_{stem}_{index:02d}_{_slug(path)}.py"


class _Files:
    """Writes files; the first time a run overwrites a different existing file, it keeps the
    old one as ``<name>.bak``."""

    def __init__(self) -> None:
        self.seen: set[Path] = set()

    def write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path not in self.seen:
            self.seen.add(path)
            if path.is_file() and path.read_text(encoding="utf-8") != text:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
        path.write_text(text, encoding="utf-8")


def _read_state(ckpt: Path) -> dict[str, Any] | None:
    path = ckpt / STATE_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"cannot read {path}: {exc}. Delete it, or run without --resume."
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("stages"), list):
        raise ValueError(  # noqa: TRY004 - a bad file is an input error like the rest
            f"{path} is not a pipeline state file; delete it to start over"
        )
    return data


def _write_state(ckpt: Path, state: dict[str, Any]) -> None:
    ckpt.mkdir(parents=True, exist_ok=True)
    tmp = ckpt / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(ckpt / STATE_FILE)


def _load_checkpoint(
    ckpt: Path, entry: dict[str, Any] | None, script_name: str
) -> tuple[str, dict[str, str]] | None:
    """The script and test files a passed stage left behind, or ``None`` if unusable."""
    if not entry or entry.get("status") != "passed":
        return None
    try:
        script = (ckpt / entry["script"]).read_text(encoding="utf-8")
        tests = {
            Path(rel).name: (ckpt / rel).read_text(encoding="utf-8")
            for rel in entry["tests"]
        }
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if Path(entry["script"]).name != script_name:
        return None
    return script, tests


def pipeline(
    spec_dir: str | Path,
    output: str | Path,
    *,
    tests_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    from_stage: str | int | None = None,
    history_dir: str | Path | None = None,
    write_failed: bool = False,
    on_stage: Callable[[StageEvent], None] | None = None,
    **forge_kwargs: Any,
) -> PipelineResult:
    """Build ``output`` from the stage files of ``spec_dir``; see the module docs.

    ``forge_kwargs`` (``llm``, ``constraints``, ``mode``, ``max_iterations``, ``calls_budget``,
    ``cost_budget``, ``timeout``, ``sandbox``, ``on_iteration``, ``on_phase``, ...) go to every
    stage's :func:`generate` / :func:`improve`; budgets and iteration limits apply **per stage**.

    The script is written to ``output`` and all test files next to it (or into ``tests_dir``)
    after every passing stage. The pipeline stops at the first stage that fails, leaving the
    outputs at the last passing stage; check ``result.passed``. With ``write_failed`` the failed
    stage's best candidate is saved under ``<checkpoint>/<stage>/failed/``.

    Args:
        checkpoint_dir: Default ``<output's folder>/.jaz-forge-pipeline/<output stem>``.
        resume: Continue a previous run: skip the leading stages that passed and whose spec file
            is unchanged (SHA-256), and start at the first that did not or changed.
        from_stage: Start at this stage (index, file name or prefix), from the checkpoint of the
            stage before it. Not together with ``resume``.
        history_dir: Save each stage's iteration history in ``<history_dir>/<stage>/``.

    Raises:
        ValueError: bad ``spec_dir``, an empty stage file, an unknown ``from_stage`` or one with
            no checkpoint to start from, or ``resume`` together with ``from_stage``.
    """
    if resume and from_stage is not None:
        raise ValueError("--resume and --from-stage cannot be used together")
    stages = discover_stages(spec_dir)
    texts = [p.read_text(encoding="utf-8") for p in stages]
    for p, text in zip(stages, texts, strict=True):
        if not text.strip():
            raise ValueError(f"stage file {p} is empty")
    shas = [_sha256(t) for t in texts]
    total = len(stages)
    out = Path(output)
    if out.is_dir():
        raise ValueError(f"-o {out} is a directory; give the path of the output file")
    script_name = out.name
    tdir = Path(tests_dir) if tests_dir is not None else out.parent
    ckpt = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else out.parent / ".jaz-forge-pipeline" / out.stem
    )
    names = [p.name for p in stages]
    start = 0
    if from_stage is not None:
        start = resolve_stage(stages, from_stage)

    state = _read_state(ckpt) if (resume or start > 0) else None
    entries: list[dict[str, Any]] = list(state["stages"]) if state else []
    script: str | None = None
    tests: dict[str, str] = {}

    if resume:
        start = 0
        while start < total and start < len(entries):
            e = entries[start]
            if (
                e.get("status") != "passed"
                or e.get("sha256") != shas[start]
                or e.get("name") != names[start]
                or _load_checkpoint(ckpt, e, script_name) is None
            ):
                break
            start += 1
    if start > 0:
        prior = entries[start - 1] if start - 1 < len(entries) else None
        loaded = _load_checkpoint(ckpt, prior, script_name)
        if loaded is None:
            how = "--from-stage" if from_stage is not None else "--resume"
            raise ValueError(
                f"{how}: no passing checkpoint for stage {start - 1} "
                f"({names[start - 1]}) in {ckpt}; run the earlier stages first"
            )
        script, tests = loaded
    entries = entries[:start]

    result = PipelineResult(
        stages=[],
        stage_names=names,
        script_name=script_name,
        script=script,
        tests=dict(tests),
        checkpoint_dir=ckpt,
        output=out,
    )
    files = _Files()
    began = time.monotonic()

    def kind_of(i: int) -> Literal["generate", "improve"]:
        return "generate" if i == 0 else "improve"

    def save_state() -> None:
        _write_state(
            ckpt,
            {
                "version": STATE_VERSION,
                "spec_dir": str(Path(spec_dir).resolve()),
                "output": str(out),
                "script_name": script_name,
                "stage_count": total,
                "stages": entries,
            },
        )

    def publish() -> None:
        """Write the latest passing build to the output location."""
        if result.script is None:
            return
        files.write(out, result.script)
        for name, source in result.tests.items():
            files.write(tdir / name, source)

    for i in range(start):
        prior_entry = entries[i]
        result.stages.append(
            StageResult(
                index=i,
                name=names[i],
                kind=kind_of(i),
                status="skipped",
                spec_sha256=shas[i],
                iterations=int(prior_entry.get("iterations", 0)),
                elapsed_s=float(prior_entry.get("elapsed_s", 0.0)),
                checkpoint=ckpt / _dir_name(stages[i]),
            )
        )
        if on_stage:
            on_stage(
                StageEvent("skipped", i, total, names[i], kind_of(i), result.stages[-1])
            )
    if start > 0:
        publish()
    save_state()

    for i in range(start, total):
        path, kind = stages[i], kind_of(i)
        if on_stage:
            on_stage(StageEvent("start", i, total, names[i], kind))
        t0 = time.monotonic()
        new_name = ""
        if i == 0:
            run = generate(texts[i], script_name=script_name, **forge_kwargs)
        else:
            assert result.script is not None
            new_name = _tests_name(script_name, i, path)
            run = improve(
                result.script,
                dict(result.tests),
                goal=texts[i],
                script_name=script_name,
                extra_tests_name=new_name,
                **forge_kwargs,
            )
        elapsed = time.monotonic() - t0
        stage = StageResult(
            index=i,
            name=names[i],
            kind=kind,
            status="passed" if run.passed else "failed",
            spec_sha256=shas[i],
            iterations=len(run.iterations),
            elapsed_s=elapsed,
            result=run,
        )
        sdir = ckpt / _dir_name(path)
        if history_dir is not None:
            run.save_history(Path(history_dir) / _dir_name(path))
        entry: dict[str, Any] = {
            "index": i,
            "name": names[i],
            "kind": kind,
            "sha256": shas[i],
            "status": stage.status,
            "iterations": stage.iterations,
            "elapsed_s": round(elapsed, 2),
        }
        if run.passed and run.candidate is not None:
            result.script = run.candidate.script
            if i == 0:
                result.tests = {run.tests_name: run.candidate.tests}
                new_name = run.tests_name
            elif has_pytest_tests(run.candidate.tests):
                result.tests[new_name] = run.candidate.tests
            else:
                new_name = ""
            stage.new_tests = new_name
            stage.tests = dict(result.tests)
            if sdir.exists():
                shutil.rmtree(sdir)
            sdir.mkdir(parents=True)
            (sdir / script_name).write_text(result.script, encoding="utf-8")
            for name, source in result.tests.items():
                (sdir / name).write_text(source, encoding="utf-8")
            stage.checkpoint = sdir
            entry["script"] = f"{sdir.name}/{script_name}"
            entry["tests"] = [f"{sdir.name}/{n}" for n in result.tests]
            entry["new_tests"] = new_name
            publish()
        else:
            stage.error = run.error or f"status {run.status}"
            entry["error"] = stage.error
            entry["run_status"] = run.status
            if write_failed and run.candidate is not None:
                failed = sdir / "failed"
                if failed.exists():
                    shutil.rmtree(failed)
                failed.mkdir(parents=True, exist_ok=True)
                for name, source in run.files().items():
                    (failed / name).write_text(source, encoding="utf-8")
                entry["failed_dir"] = f"{sdir.name}/failed"
        entries.append(entry)
        save_state()
        result.stages.append(stage)
        if on_stage:
            on_stage(StageEvent(stage.status, i, total, names[i], kind, stage))  # type: ignore[arg-type]
        if not run.passed:
            break
    result.elapsed_s = time.monotonic() - began
    return result
