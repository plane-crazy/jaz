"""``jaz-forge pipeline``: stage discovery, test ratcheting, checkpoints, resume, the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jaz.forge import (
    Candidate,
    ForgeResult,
    PipelineResult,
    discover_stages,
    improve,
    pipeline,
)
from jaz.forge import _pipeline as pl
from jaz.forge._cli import build_parser, main

from .conftest import FakeModel, fenced

# --- scripted stages: add, then sub, then mul -------------------------------------------------

S0 = '''"""Arithmetic."""


def add(a: int, b: int) -> int:
    """Return a plus b."""
    return a + b


if __name__ == "__main__":
    print(add(2, 3))
'''
S1 = S0.replace(
    "\n\nif __name__",
    '\n\ndef sub(a: int, b: int) -> int:\n    """Return a minus b."""\n    return a - b\n\n\nif __name__',
)
S2 = S1.replace(
    "\n\nif __name__",
    '\n\ndef mul(a: int, b: int) -> int:\n    """Return a times b."""\n    return a * b\n\n\nif __name__',
)
S2_BROKEN = S2.replace("return a + b", "return a - b")  # breaks the stage 0 test

T0 = "import script\n\n\ndef test_add() -> None:\n    assert script.add(2, 3) == 5\n"
T1 = "import script\n\n\ndef test_sub() -> None:\n    assert script.sub(5, 3) == 2\n"
T2 = "import script\n\n\ndef test_mul() -> None:\n    assert script.mul(2, 3) == 6\n"

COMMON = {"mode": "direct", "lint": False, "max_iterations": 2}


def model(s1: str = S1, s2: str = S2, t1: str = T1, t2: str = T2) -> FakeModel:
    return FakeModel(
        write_script=fenced(S0),
        write_tests=fenced(T0),
        improve_script=[fenced(s1), fenced(s2)],
        improve_tests=[fenced(t1), fenced(t2)],
    )


@pytest.fixture
def specs(tmp_path: Path) -> Path:
    d = tmp_path / "specs"
    d.mkdir()
    (d / "00-core.md").write_text("Write add(a, b).")
    (d / "01-sub.md").write_text("Add sub(a, b).")
    (d / "02-mul.md").write_text("Add mul(a, b).")
    (d / "README.md").write_text("about these specs")
    return d


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "build" / "script.py"


def run(specs: Path, out: Path, m: FakeModel, **kw) -> PipelineResult:
    return pipeline(specs, out, llm=m.llm, **COMMON, **kw)


def state(out: Path) -> dict:
    return json.loads(
        (out.parent / ".jaz-forge-pipeline" / "script" / "state.json").read_text()
    )


# --- discovery --------------------------------------------------------------------------------


def names(paths: list[Path]) -> list[str]:
    return [p.name for p in paths]


def test_numeric_prefixes_sort_numerically_not_alphabetically(tmp_path: Path) -> None:
    for n in ["10-last.md", "02-b.md", "00-a.md", "1-c.txt", "01_d.md"]:
        (tmp_path / n).write_text("x")
    assert names(discover_stages(tmp_path)) == [
        "00-a.md",
        "01_d.md",
        "1-c.txt",
        "02-b.md",
        "10-last.md",
    ]


def test_readme_hidden_and_other_files_are_ignored(tmp_path: Path) -> None:
    for n in ["00-a.md", "01-b.txt", "README.md", "readme.md", ".02-hidden.md"]:
        (tmp_path / n).write_text("x")
    (tmp_path / "notes.md").write_text("not numbered: ignored next to numbered files")
    (tmp_path / "03-code.py").write_text("x")
    (tmp_path / "04-dir.md").mkdir()
    assert names(discover_stages(tmp_path)) == ["00-a.md", "01-b.txt"]


def test_without_numbered_files_all_are_stages_sorted(tmp_path: Path) -> None:
    for n in ["zeta.md", "alpha.txt", "mid.md", "README.md", ".hidden.md"]:
        (tmp_path / n).write_text("x")
    assert names(discover_stages(tmp_path)) == ["alpha.txt", "mid.md", "zeta.md"]


def test_discovery_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        discover_stages(tmp_path / "nope")
    f = tmp_path / "file.md"
    f.write_text("x")
    with pytest.raises(ValueError, match="not a directory"):
        discover_stages(f)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no stage files"):
        discover_stages(empty)
    (empty / "README.md").write_text("x")
    with pytest.raises(ValueError, match="no stage files"):
        discover_stages(empty)


def test_resolve_stage(specs: Path) -> None:
    stages = discover_stages(specs)
    assert pl.resolve_stage(stages, 2) == 2
    assert pl.resolve_stage(stages, "1") == 1
    assert pl.resolve_stage(stages, "02") == 2
    assert pl.resolve_stage(stages, "01-sub") == 1
    assert pl.resolve_stage(stages, "01-sub.md") == 1
    assert pl.resolve_stage(stages, "02-m") == 2
    assert pl.resolve_stage(stages, "0") == 0
    for bad in ["7", "nope", "03"]:
        with pytest.raises(ValueError):
            pl.resolve_stage(stages, bad)


# --- the multi-stage run ----------------------------------------------------------------------


def test_generate_then_improve_then_improve(specs: Path, out: Path) -> None:
    m = model()
    res = run(specs, out, m)
    assert res.passed
    assert m.kinds() == [
        "write_script",
        "write_tests",
        "improve_script",
        "improve_tests",
        "improve_script",
        "improve_tests",
    ]
    assert [s.kind for s in res.stages] == ["generate", "improve", "improve"]
    assert [s.status for s in res.stages] == ["passed"] * 3
    # Stage 0's spec and the later stages' goals went to the model.
    assert "Write add(a, b)." in m.prompts("write_script")[0]
    assert "Add sub(a, b)." in m.prompts("improve_script")[0]
    assert "Add mul(a, b)." in m.prompts("improve_script")[1]
    # Final outputs: the script and every test file, beside it.
    assert out.read_text() == S2
    assert (out.parent / "test_script.py").read_text() == T0
    assert (out.parent / "test_script_01_sub.py").read_text() == T1
    assert (out.parent / "test_script_02_mul.py").read_text() == T2
    assert list(res.tests) == [
        "test_script.py",
        "test_script_01_sub.py",
        "test_script_02_mul.py",
    ]
    assert res.files()["script.py"] == S2
    assert "pipeline: passed (3/3" in res.summary()


def test_later_stages_start_from_the_latest_script_with_all_tests_locked(
    specs: Path, out: Path
) -> None:
    m = model()
    run(specs, out, m)
    first, second = m.prompts("improve_script")
    assert (
        "def sub" not in first.split("Add sub")[0]
    )  # stage 1 starts from stage 0's script
    assert "def add" in first
    # Stage 2 sees the latest script and *both* earlier test files.
    assert "def sub" in second
    assert "test_add" in second and "test_sub" in second


def test_ratcheting_runs_every_earlier_test_and_names_the_broken_stage(
    specs: Path, out: Path
) -> None:
    m = model(s2=S2_BROKEN)
    res = run(specs, out, m)
    assert not res.passed
    failed = res.failed_stage
    assert failed is not None and failed.name == "02-mul.md"
    report = str(failed.result.iterations[-1].report)  # type: ignore[union-attr]
    # The stage 0 test, locked in its own file, failed in stage 2.
    assert "test_script.py" in report and "test_add" in report
    assert "pytest" in [c.name for c in failed.result.iterations[-1].report.failed]  # type: ignore[union-attr]


def test_checkpoints_and_state_are_written_after_each_passing_stage(
    specs: Path, out: Path
) -> None:
    res = run(specs, out, model())
    ckpt = out.parent / ".jaz-forge-pipeline" / "script"
    assert res.checkpoint_dir == ckpt
    assert (ckpt / "00-core" / "script.py").read_text() == S0
    assert sorted(p.name for p in (ckpt / "00-core").iterdir()) == [
        "script.py",
        "test_script.py",
    ]
    assert (ckpt / "01-sub" / "script.py").read_text() == S1
    assert sorted(p.name for p in (ckpt / "02-mul").iterdir()) == [
        "script.py",
        "test_script.py",
        "test_script_01_sub.py",
        "test_script_02_mul.py",
    ]
    st = state(out)
    assert st["version"] == 1 and st["script_name"] == "script.py"
    assert [(e["index"], e["name"], e["status"]) for e in st["stages"]] == [
        (0, "00-core.md", "passed"),
        (1, "01-sub.md", "passed"),
        (2, "02-mul.md", "passed"),
    ]
    e1 = st["stages"][1]
    assert e1["sha256"] == pl._sha256("Add sub(a, b).")
    assert e1["iterations"] == 1 and e1["elapsed_s"] >= 0
    assert e1["script"] == "01-sub/script.py"
    assert e1["tests"] == ["01-sub/test_script.py", "01-sub/test_script_01_sub.py"]


def test_each_passing_stage_updates_the_output_before_the_next_runs(
    specs: Path, out: Path
) -> None:
    seen: list[tuple[str, str]] = []

    def on_stage(ev: pl.StageEvent) -> None:
        if ev.kind == "start":
            seen.append((ev.name, out.read_text() if out.exists() else ""))

    run(specs, out, model(), on_stage=on_stage)
    assert seen == [("00-core.md", ""), ("01-sub.md", S0), ("02-mul.md", S1)]


def test_custom_checkpoint_tests_and_history_dirs(
    specs: Path, out: Path, tmp_path: Path
) -> None:
    ck, td, hd = tmp_path / "ck", tmp_path / "tests", tmp_path / "hist"
    res = run(specs, out, model(), checkpoint_dir=ck, tests_dir=td, history_dir=hd)
    assert res.passed
    assert (ck / "state.json").is_file() and (ck / "02-mul" / "script.py").is_file()
    assert (td / "test_script_02_mul.py").read_text() == T2
    assert not (out.parent / "test_script.py").exists()
    for stage in ["00-core", "01-sub", "02-mul"]:
        assert any((hd / stage).iterdir())


def test_a_stage_that_adds_no_tests_adds_no_test_file(specs: Path, out: Path) -> None:
    res = run(specs, out, model(t1="# nothing new\n"))
    assert res.passed
    assert "test_script_01_sub.py" not in res.tests
    assert state(out)["stages"][1]["tests"] == ["01-sub/test_script.py"]


def test_stage_fan_out_receives_accumulated_tests(
    specs: Path, out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object, dict]] = []

    def fake_generate(spec: str, **kw):
        calls.append(("generate", spec, kw))
        return ForgeResult(
            status="passed",
            iterations=[],
            candidate=Candidate(script=S0, tests=T0),
            script_name=kw["script_name"],
        )

    def fake_improve(script: str, tests=None, *, goal: str, **kw):
        calls.append(("improve", goal, {"tests": tests, "script": script, **kw}))
        n = len(calls) - 1
        return ForgeResult(
            status="passed",
            iterations=[],
            candidate=Candidate(script=script + f"# {n}\n", tests=[T1, T2][n - 1]),
            script_name=kw["script_name"],
        )

    monkeypatch.setattr(pl, "generate", fake_generate)
    monkeypatch.setattr(pl, "improve", fake_improve)
    res = pipeline(specs, out, llm=object(), mode="direct")
    assert res.passed
    assert [c[0] for c in calls] == ["generate", "improve", "improve"]
    assert (
        calls[0][1] == "Write add(a, b)." and calls[0][2]["script_name"] == "script.py"
    )
    assert calls[1][1] == "Add sub(a, b)."
    assert calls[1][2]["tests"] == {"test_script.py": T0}
    assert calls[1][2]["extra_tests_name"] == "test_script_01_sub.py"
    assert calls[2][2]["tests"] == {
        "test_script.py": T0,
        "test_script_01_sub.py": T1,
    }
    assert calls[2][2]["script"].endswith("# 1\n")
    assert calls[2][2]["llm"] is not None and calls[2][2]["mode"] == "direct"


# --- failure, resume, from-stage ----------------------------------------------------------------


def test_a_failing_stage_stops_the_run_and_keeps_the_last_good_build(
    specs: Path, out: Path
) -> None:
    m = model(s2=S2_BROKEN)
    res = run(specs, out, m)
    assert not res.passed
    assert [s.status for s in res.stages] == ["passed", "passed", "failed"]
    assert res.script == S1 and list(res.tests) == [
        "test_script.py",
        "test_script_01_sub.py",
    ]
    assert out.read_text() == S1  # not the failed candidate
    assert not (out.parent / "test_script_02_mul.py").exists()
    ckpt = out.parent / ".jaz-forge-pipeline" / "script"
    assert (ckpt / "01-sub" / "script.py").read_text() == S1
    assert not (ckpt / "02-mul").exists()
    last = state(out)["stages"][-1]
    assert last["status"] == "failed" and last["name"] == "02-mul.md"
    assert last["run_status"] == "max_iterations" and "error" in last
    assert "FAILED" in res.summary() and "02-mul.md" in res.summary()


def test_write_failed_saves_the_candidate_beside_the_checkpoints(
    specs: Path, out: Path
) -> None:
    m = model(s2=S2_BROKEN)
    res = run(specs, out, m, write_failed=True)
    assert not res.passed
    failed = out.parent / ".jaz-forge-pipeline" / "script" / "02-mul" / "failed"
    assert (failed / "script.py").read_text() == S2_BROKEN
    assert (failed / "test_script_02_mul.py").read_text() == T2
    # The last passing checkpoint and the output are untouched.
    assert out.read_text() == S1
    assert (
        out.parent / ".jaz-forge-pipeline" / "script" / "01-sub" / "script.py"
    ).read_text() == S1
    assert state(out)["stages"][-1]["failed_dir"] == "02-mul/failed"


def test_resume_skips_passed_stages_and_continues_at_the_failed_one(
    specs: Path, out: Path
) -> None:
    run(specs, out, model(s2=S2_BROKEN))
    m = FakeModel(
        write_script=fenced("raise SystemExit('generate must not run')"),
        write_tests=fenced("x"),
        improve_script=fenced(S2),
        improve_tests=fenced(T2),
    )
    events: list[tuple[str, str]] = []
    res = run(
        specs, out, m, resume=True, on_stage=lambda e: events.append((e.kind, e.name))
    )
    assert res.passed
    assert m.kinds() == ["improve_script", "improve_tests"]
    assert [s.status for s in res.stages] == ["skipped", "skipped", "passed"]
    assert events[:2] == [("skipped", "00-core.md"), ("skipped", "01-sub.md")]
    # Stage 2 started from stage 1's checkpoint and its locked tests.
    assert "def sub" in m.prompts("improve_script")[0]
    assert "test_sub" in m.prompts("improve_script")[0]
    assert out.read_text() == S2
    assert (out.parent / "test_script_02_mul.py").read_text() == T2
    assert [e["status"] for e in state(out)["stages"]] == ["passed"] * 3
    assert "resumed from checkpoint" in res.summary()


def test_resume_when_everything_passed_does_nothing_but_restore_the_outputs(
    specs: Path, out: Path
) -> None:
    run(specs, out, model())
    out.unlink()
    m = FakeModel()
    res = run(specs, out, m, resume=True)
    assert res.passed and m.calls == []
    assert all(s.status == "skipped" for s in res.stages)
    assert out.read_text() == S2


def test_resume_reruns_from_the_first_stage_whose_spec_changed(
    specs: Path, out: Path
) -> None:
    run(specs, out, model())
    (specs / "01-sub.md").write_text("Add sub(a, b), and make it clamp at zero.")
    m = FakeModel(
        write_script=fenced("raise SystemExit('generate must not run')"),
        write_tests=fenced("x"),
        improve_script=[fenced(S1), fenced(S2)],
        improve_tests=[fenced(T1), fenced(T2)],
    )
    res = run(specs, out, m, resume=True)
    assert res.passed
    assert [s.status for s in res.stages] == ["skipped", "passed", "passed"]
    # Stage 2 was re-run too, even though its own file did not change.
    assert m.kinds() == ["improve_script", "improve_tests"] * 2
    assert "clamp at zero" in m.prompts("improve_script")[0]
    sha = state(out)["stages"][1]["sha256"]
    assert sha == pl._sha256("Add sub(a, b), and make it clamp at zero.")


def test_resume_without_a_state_file_starts_from_the_beginning(
    specs: Path, out: Path
) -> None:
    m = model()
    res = run(specs, out, m, resume=True)
    assert res.passed and m.kinds()[0] == "write_script"


def test_resume_with_a_missing_checkpoint_file_reruns_that_stage(
    specs: Path, out: Path
) -> None:
    run(specs, out, model())
    (out.parent / ".jaz-forge-pipeline" / "script" / "02-mul" / "script.py").unlink()
    m = FakeModel(improve_script=fenced(S2), improve_tests=fenced(T2))
    res = run(specs, out, m, resume=True)
    assert [s.status for s in res.stages] == ["skipped", "skipped", "passed"]


def test_without_resume_a_rerun_starts_over(specs: Path, out: Path) -> None:
    run(specs, out, model())
    m = model()
    run(specs, out, m)
    assert m.kinds()[0] == "write_script"


def test_from_stage_by_index_and_by_name(specs: Path, out: Path) -> None:
    run(specs, out, model())
    for sel in [2, "2", "02", "02-mul", "02-mul.md", "02-m"]:
        m = FakeModel(improve_script=fenced(S2), improve_tests=fenced(T2))
        res = run(specs, out, m, from_stage=sel)
        assert res.passed, sel
        assert m.kinds() == ["improve_script", "improve_tests"], sel
        assert [s.status for s in res.stages] == ["skipped", "skipped", "passed"]
        assert "def sub" in m.prompts("improve_script")[0]


def test_from_stage_reruns_even_a_passed_stage_and_drops_later_state(
    specs: Path, out: Path
) -> None:
    run(specs, out, model())
    m = FakeModel(
        improve_script=[fenced(S1), fenced(S2)], improve_tests=[fenced(T1), fenced(T2)]
    )
    res = run(specs, out, m, from_stage="01-sub")
    assert res.passed
    assert [s.status for s in res.stages] == ["skipped", "passed", "passed"]
    assert m.kinds() == ["improve_script", "improve_tests"] * 2
    assert [e["name"] for e in state(out)["stages"]] == [
        "00-core.md",
        "01-sub.md",
        "02-mul.md",
    ]


def test_from_stage_zero_is_a_full_run(specs: Path, out: Path) -> None:
    m = model()
    res = run(specs, out, m, from_stage=0)
    assert res.passed and m.kinds()[0] == "write_script"


def test_from_stage_without_a_checkpoint_is_a_clean_error(
    specs: Path, out: Path
) -> None:
    with pytest.raises(ValueError, match="no passing checkpoint for stage 1"):
        run(specs, out, FakeModel(), from_stage=2)
    assert not out.exists()


def test_from_stage_after_a_failed_prior_stage_is_a_clean_error(
    specs: Path, out: Path
) -> None:
    run(specs, out, model(s2=S2_BROKEN))  # stage 2 failed, stage 1 passed
    with pytest.raises(ValueError, match="out of range"):
        run(specs, out, FakeModel(), from_stage="03")
    # Skipping ahead past the failure: stage 2 has no passing checkpoint to start stage 3 from.
    (specs / "03-div.md").write_text("Add div.")
    with pytest.raises(ValueError, match="no passing checkpoint for stage 2"):
        run(specs, out, FakeModel(), from_stage=3)


def test_bad_arguments(specs: Path, out: Path) -> None:
    with pytest.raises(ValueError, match="cannot be used together"):
        run(specs, out, FakeModel(), resume=True, from_stage=1)
    with pytest.raises(ValueError, match="no stage matches"):
        run(specs, out, FakeModel(), from_stage="zzz")
    (specs / "03-blank.md").write_text("  \n")
    with pytest.raises(ValueError, match="is empty"):
        run(specs, out, FakeModel())
    (specs / "03-blank.md").unlink()
    out.parent.mkdir()
    with pytest.raises(ValueError, match="is a directory"):
        run(specs, out.parent, FakeModel())


def test_a_corrupt_state_file_is_a_clean_error_with_resume(
    specs: Path, out: Path
) -> None:
    ck = out.parent / ".jaz-forge-pipeline" / "script"
    ck.mkdir(parents=True)
    (ck / "state.json").write_text("{not json")
    with pytest.raises(ValueError, match="cannot read"):
        run(specs, out, FakeModel(), resume=True)


# --- improve() with several locked test files ---------------------------------------------------


def test_improve_locks_a_mapping_of_test_files(tmp_path: Path) -> None:
    m = FakeModel(improve_script=fenced(S2), improve_tests=fenced("# nothing new\n"))
    res = improve(
        S1,
        {"test_script.py": T0, "test_script_01_sub.py": T1},
        goal="add mul",
        llm=m.llm,
        mode="direct",
        lint=False,
        extra_tests_name="test_script_02_mul.py",
    )
    assert res.passed
    prompt = m.prompts("improve_script")[0]
    assert "# ===== test_script.py =====" in prompt and "test_sub" in prompt
    assert res.tests_name == "test_script_02_mul.py"


def test_improve_mapping_really_runs_every_locked_file() -> None:
    m = FakeModel(improve_script=fenced(S2_BROKEN), improve_tests=fenced("# none\n"))
    res = improve(
        S1,
        {"test_script.py": T0, "test_script_01_sub.py": T1},
        goal="add mul",
        llm=m.llm,
        mode="direct",
        lint=False,
        max_iterations=1,
    )
    assert not res.passed
    assert "test_script.py" in str(res.iterations[0].report)


def test_improve_rejects_an_extra_name_that_collides_with_a_locked_file() -> None:
    with pytest.raises(ValueError, match="collide"):
        improve(
            S1,
            {"test_script_extra.py": T0},
            goal="x",
            llm=FakeModel().llm,
            mode="direct",
        )


# --- the command line ---------------------------------------------------------------------------


def test_parser_accepts_the_pipeline_arguments(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "pipeline",
            "specs",
            "-o",
            "x/script.py",
            "--tests-dir",
            "t",
            "--checkpoint-dir",
            "ck",
            "--resume",
            "--history-dir",
            "h",
            "--write-failed",
            "--model",
            "m",
            "--max-iterations",
            "3",
            "--nosandbox",
            "-q",
        ]
    )
    assert (args.spec_dir, args.output, args.tests_dir) == ("specs", "x/script.py", "t")
    assert args.checkpoint_dir == "ck" and args.resume and args.from_stage is None
    assert args.history_dir == "h" and args.write_failed and args.sandbox == "none"
    assert args.max_iterations == 3 and args.quiet
    defaults = build_parser().parse_args(["pipeline", "s", "-o", "o.py"])
    assert (defaults.max_calls, defaults.max_iterations, defaults.llm_timeout) == (
        30,
        10,
        900.0,
    )
    assert (
        build_parser()
        .parse_args(["pipeline", "s", "-o", "o.py", "--from-stage", "02"])
        .from_stage
        == "02"
    )


def cli(specs: Path, out: Path, m: FakeModel, *extra: str) -> int:
    return main(
        [
            "pipeline",
            str(specs),
            "-o",
            str(out),
            "--mode",
            "direct",
            "--no-lint",
            "--max-iterations",
            "2",
            "--no-progress",
            *extra,
        ],
        llm=m.llm,
    )


def test_cli_end_to_end(
    specs: Path, out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(specs, out, model()) == 0
    err = capsys.readouterr().err
    assert "=== [1/3] 00-core.md (generate) ===" in err
    assert "=== [2/3] 01-sub.md (improve) ===" in err
    assert "=== [3/3] 02-mul.md (improve) ===" in err
    assert "--- [1/3] 00-core.md passed in " in err
    assert "pipeline: passed (3/3 stage(s) ok" in err
    assert f"checkpoints: {out.parent / '.jaz-forge-pipeline' / 'script'}" in err
    assert out.read_text() == S2
    assert (out.parent / "test_script_02_mul.py").is_file()


def test_cli_failure_exits_1_and_resume_finishes(
    specs: Path, out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(specs, out, model(s2=S2_BROKEN)) == 1
    err = capsys.readouterr().err
    assert "02-mul.md FAILED" in err and "--resume" in err
    assert out.read_text() == S1
    m = FakeModel(improve_script=fenced(S2), improve_tests=fenced(T2))
    assert cli(specs, out, m, "--resume") == 0
    err = capsys.readouterr().err
    assert "=== [1/3] 00-core.md: skipped" in err
    assert out.read_text() == S2


def test_cli_from_stage(
    specs: Path, out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(specs, out, model()) == 0
    m = FakeModel(improve_script=fenced(S2), improve_tests=fenced(T2))
    assert cli(specs, out, m, "--from-stage", "02") == 0
    assert m.kinds() == ["improve_script", "improve_tests"]


@pytest.mark.parametrize("which", ["missing", "empty"])
def test_cli_bad_spec_dir_exits_2(
    tmp_path: Path, out: Path, which: str, capsys: pytest.CaptureFixture[str]
) -> None:
    d = tmp_path / "nothing"
    if which == "empty":
        d.mkdir()
    assert cli(d, out, FakeModel()) == 2
    assert "jaz-forge pipeline:" in capsys.readouterr().err


def test_cli_resume_with_no_checkpoint_to_start_from_exits_2(
    specs: Path, out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli(specs, out, FakeModel(), "--from-stage", "2") == 2
    assert "no passing checkpoint" in capsys.readouterr().err
    assert cli(specs, out, FakeModel(), "--resume", "--from-stage", "1") == 2
