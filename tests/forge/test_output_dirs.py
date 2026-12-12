"""Missing parent directories of ``-o`` / ``--tests-out`` are created."""

from __future__ import annotations

import pytest

from jaz.forge._cli import main

from .conftest import FIXED, TESTS, fenced


def test_generate_writes_into_a_missing_nested_directory(tmp_path, fake):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    out = tmp_path / "new" / "nested" / "script.py"
    code = main(["generate", "add", "-o", str(out), "--mode", "direct"], llm=model.llm)
    assert code == 0
    assert out.read_text() == FIXED
    assert (out.parent / "test_script.py").read_text() == TESTS


def test_generate_tests_out_in_its_own_missing_directory(tmp_path, fake):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    out = tmp_path / "a" / "script.py"
    tests_out = tmp_path / "b" / "deep" / "test_script.py"
    code = main(
        [
            "generate",
            "add",
            "-o",
            str(out),
            "--tests-out",
            str(tests_out),
            "--mode",
            "direct",
        ],
        llm=model.llm,
    )
    assert code == 0
    assert out.exists() and tests_out.read_text() == TESTS


def test_improve_writes_into_a_missing_nested_directory(tmp_path, fake):
    (tmp_path / "script.py").write_text(FIXED)
    (tmp_path / "test_script.py").write_text(TESTS)
    model = fake(improve_script=fenced(FIXED), improve_tests=fenced("# no new tests"))
    out = tmp_path / "improved" / "deeper" / "script.py"
    code = main(
        [
            "improve",
            str(tmp_path / "script.py"),
            "--tests",
            str(tmp_path / "test_script.py"),
            "-o",
            str(out),
            "--mode",
            "direct",
        ],
        llm=model.llm,
    )
    assert code == 0
    assert out.read_text() == FIXED
    assert (tmp_path / "script.py").read_text() == FIXED  # original untouched


def test_improve_still_requires_the_script_file_name(tmp_path, fake):
    (tmp_path / "script.py").write_text(FIXED)
    with pytest.raises(SystemExit, match="must keep the script's file name"):
        main(
            [
                "improve",
                str(tmp_path / "script.py"),
                "-o",
                str(tmp_path / "x" / "other.py"),
            ],
            llm=object(),
        )
    assert not (tmp_path / "x").exists()


def test_an_existing_directory_as_output_is_a_clean_error(tmp_path, fake):
    (tmp_path / "d").mkdir()
    with pytest.raises(SystemExit, match="is a directory"):
        main(["generate", "add", "-o", str(tmp_path / "d")], llm=object())
    (tmp_path / "script.py").write_text(FIXED)
    d2 = tmp_path / "out"
    d2.mkdir()
    (d2 / "script.py").mkdir()
    with pytest.raises(SystemExit, match="is a directory"):
        main(
            ["improve", str(tmp_path / "script.py"), "-o", str(d2 / "script.py")],
            llm=object(),
        )
