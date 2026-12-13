"""``jaz-forge`` command line, with the model injected."""

from __future__ import annotations

import pytest

from jaz.forge._cli import main

from .conftest import BUGGY, FIXED, TESTS, fenced, ret


def test_generate_writes_script_and_tests(fake, tmp_path, capsys):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(FIXED),
    )
    out = tmp_path / "script.py"
    hist = tmp_path / "hist"
    code = main(
        ["generate", "add two ints", "-o", str(out), "--history-dir", str(hist)],
        llm=model.llm,
    )
    assert code == 0
    assert out.read_text() == FIXED
    assert (tmp_path / "test_script.py").read_text() == TESTS
    assert (hist / "history.json").exists()
    err = capsys.readouterr().err
    assert "not a security sandbox" in err and "status: passed" in err


def test_generate_failure_writes_nothing_and_exits_1(fake, tmp_path):
    model = fake(
        write_script=ret(BUGGY),
        write_tests=ret(TESTS),
        repair_tests=ret(TESTS),
        repair_script=ret(BUGGY),
    )
    out = tmp_path / "script.py"
    assert (
        main(["generate", "x", "-o", str(out), "--max-iterations", "2"], llm=model.llm)
        == 1
    )
    assert not out.exists()
    assert (
        main(
            [
                "generate",
                "x",
                "-o",
                str(out),
                "--max-iterations",
                "1",
                "--write-failed",
            ],
            llm=model.llm,
        )
        == 1
    )
    assert out.read_text() == BUGGY


def test_spec_file(fake, tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text("add two ints")
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    assert (
        main(
            ["generate", "--spec-file", str(spec), "-o", str(tmp_path / "script.py")],
            llm=model.llm,
        )
        == 0
    )
    assert "add two ints" in "\n".join(str(m["content"]) for m in model.calls[0][1])


def test_improve_in_place_with_backup(fake, tmp_path):
    from .test_forge import EXTRA, IMPROVED

    script = tmp_path / "script.py"
    tests = tmp_path / "test_script.py"
    script.write_text(FIXED)
    tests.write_text(TESTS)
    model = fake(improve_script=ret(IMPROVED), improve_tests=ret(EXTRA))
    code = main(
        ["improve", str(script), "--tests", str(tests), "--goal", "add sub"],
        llm=model.llm,
    )
    assert code == 0
    assert script.read_text() == IMPROVED
    assert (tmp_path / "script.py.bak").read_text() == FIXED
    assert tests.read_text() == TESTS  # locked: untouched
    assert (tmp_path / "test_script_extra.py").read_text() == EXTRA


def test_check_command_needs_no_model(tmp_path, capsys):
    (tmp_path / "script.py").write_text(BUGGY)
    (tmp_path / "test_script.py").write_text(TESTS)
    assert main(["check", str(tmp_path / "script.py")]) == 1
    assert "assert -1 == 5" in capsys.readouterr().out
    (tmp_path / "script.py").write_text(FIXED)
    assert main(["check", str(tmp_path / "script.py")]) == 0


def test_missing_model_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("JAZ_FORGE_MODEL", raising=False)
    with pytest.raises(SystemExit, match="no model"):
        main(["generate", "x", "-o", str(tmp_path / "s.py")])


def test_offline_example_runs(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "examples" / "forge_script.py"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "forge_out").mkdir()
    monkeypatch.setattr(sys, "argv", [str(example), "--offline"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(example), run_name="__main__")
    assert exc.value.code == 0
    assert (tmp_path / "forge_out" / "wordfreq.py").exists()


def test_mode_flag_and_progress_line(fake, tmp_path, capsys):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    out = tmp_path / "script.py"
    code = main(["generate", "add", "-o", str(out), "--mode", "direct"], llm=model.llm)
    assert code == 0
    assert "[1] generate (direct): all checks passed" in capsys.readouterr().err


def test_failed_agent_run_prints_the_direct_hint(fake, tmp_path, capsys):
    model = fake(write_script="print('stuck')", write_tests=ret(TESTS))
    code = main(
        [
            "generate",
            "add",
            "-o",
            str(tmp_path / "s.py"),
            "--mode",
            "agent",
            "--max-turns",
            "2",
            "--max-iterations",
            "1",
        ],
        llm=model.llm,
    )
    assert code == 1
    assert "hint: the model struggled with the agent REPL; try --mode direct" in (
        capsys.readouterr().err
    )


def test_default_max_turns_is_small():
    from jaz.forge._cli import build_parser

    args = build_parser().parse_args(["generate", "x"])
    assert args.max_turns == 10 and args.mode == "auto"
