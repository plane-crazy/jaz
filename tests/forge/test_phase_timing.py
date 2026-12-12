"""Finished phases kept as permanent lines, and per-phase timings in the summaries."""

from __future__ import annotations

import io
import re

from jaz.forge import Iteration, PhaseEvent, generate, improve
from jaz.forge._cli import main
from jaz.forge._progress import ProgressDisplay
from jaz.forge._types import Candidate, ForgeResult, RunReport

from .conftest import BUGGY, FIXED, TESTS, fenced


class FakeTTY(io.StringIO):
    def __init__(self, tty: bool = True) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def visible(text: str) -> str:
    """What a terminal would show: on each line, only what follows the last ``\\r``."""
    return "\n".join(chunk.split("\r")[-1] for chunk in text.split("\n"))


def drive(d: ProgressDisplay, clock: Clock, *steps: tuple[float, PhaseEvent]) -> None:
    for at, event in steps:
        clock.now = at
        d.update(event)


# --- TTY: finished phases become permanent lines -----------------------------------------


def test_tty_commits_each_finished_phase_with_its_elapsed_time():
    stream, clock = FakeTTY(tty=True), Clock()
    d = ProgressDisplay(stream, clock=clock)
    d.start()
    try:
        drive(
            d,
            clock,
            (0.0, PhaseEvent(1, 10, "direct", "generating script")),
            (14.2, PhaseEvent(1, 10, "direct", "generating tests")),
            (32.2, PhaseEvent(1, 10, "direct", "running checks")),
            (32.5, PhaseEvent(1, 10, "direct", "running checks (pytest)")),
        )
        clock.now = 32.8
        d.finish_iteration()
        d.print("[1] generate (direct): all checks passed (32.8s: script 14.2s)")
    finally:
        d.stop()
    out = visible(stream.getvalue())
    lines = [ln for ln in out.split("\n") if ln.strip()]
    assert lines == [
        "  [1/10] generating script (direct): 14.2s",
        "  [1/10] generating tests (direct): 18.0s",
        "  [1/10] running checks (direct): 0.6s",
        "[1] generate (direct): all checks passed (32.8s: script 14.2s)",
    ]
    out.encode("ascii")
    assert "\u2026" not in stream.getvalue()


def test_tty_next_iteration_starts_a_new_phase_and_stop_discards_an_unfinished_one():
    stream, clock = FakeTTY(tty=True), Clock()
    d = ProgressDisplay(stream, clock=clock)
    d.start()
    drive(
        d,
        clock,
        (0.0, PhaseEvent(1, 10, "direct", "running checks")),
        (1.0, PhaseEvent(2, 10, "direct", "running checks")),  # same key, new iteration
        (3.0, PhaseEvent(2, 10, "direct", "repairing script")),
    )
    d.stop()  # interrupted mid-phase: nothing committed for it
    d.stop()
    lines = [ln for ln in visible(stream.getvalue()).split("\n") if ln.strip()]
    assert lines == [
        "  [1/10] running checks (direct): 1.0s",
        "  [2/10] running checks (direct): 2.0s",
    ]


def test_finish_iteration_is_idempotent_and_paused_leaves_phases_alone():
    stream, clock = FakeTTY(tty=True), Clock()
    d = ProgressDisplay(stream, clock=clock)
    d.start()
    drive(d, clock, (0.0, PhaseEvent(1, 10, "agent", "generating script")))
    clock.now = 2.0
    with d.paused():
        pass
    d.finish_iteration()
    d.finish_iteration()
    d.print("result")
    d.stop()
    lines = [ln for ln in visible(stream.getvalue()).split("\n") if ln.strip()]
    assert lines == ["  [1/10] generating script (agent): 2.0s", "result"]


def test_disabled_display_commits_nothing():
    stream = FakeTTY(tty=True)
    with ProgressDisplay(stream, enabled=False) as d:
        d.update(PhaseEvent(1, 10, "direct", "generating script"))
        d.update(PhaseEvent(1, 10, "direct", "generating tests"))
        d.finish_iteration()
    assert stream.getvalue() == ""


def test_cli_tty_keeps_phase_lines_between_results(fake, tmp_path, monkeypatch):
    stream = FakeTTY(tty=True)
    monkeypatch.setattr("sys.stderr", stream)
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    assert (
        main(
            ["generate", "add", "-o", str(tmp_path / "script.py"), "--mode", "direct"],
            llm=model.llm,
        )
        == 0
    )
    text = visible(stream.getvalue())
    assert re.search(
        r"^  \[1/10\] generating script \(direct\): \d+\.\ds$", text, re.MULTILINE
    )
    assert re.search(
        r"^  \[1/10\] generating tests \(direct\): \d+\.\ds$", text, re.MULTILINE
    )
    assert re.search(
        r"^  \[2/10\] repairing script \(after failed pytest\) \(direct\): \d+\.\ds$",
        text,
        re.MULTILINE,
    )
    # phases come before their round's result line
    assert text.index("[1/10] generating script (direct): ") < text.index(
        "[1] generate"
    )
    assert text.index("[2/10] repairing script") < text.index("[2] repair")


def test_cli_non_tty_prints_finished_phases_without_frames(fake, tmp_path, capsys):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    assert (
        main(
            ["generate", "add", "-o", str(tmp_path / "script.py"), "--mode", "direct"],
            llm=model.llm,
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "\r" not in err
    assert re.search(
        r"^  \[1/10\] generating script \(direct\): \d+\.\ds$", err, re.MULTILINE
    )
    assert re.search(
        r"^  \[1/10\] running checks \(direct\): \d+\.\ds$", err, re.MULTILINE
    )
    assert "..." not in err.replace("note:", "")


def test_cli_no_progress_prints_no_phase_lines_but_keeps_results(
    fake, tmp_path, monkeypatch
):
    stream = FakeTTY(tty=True)
    monkeypatch.setattr("sys.stderr", stream)
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    args = [
        "generate",
        "add",
        "-o",
        str(tmp_path / "script.py"),
        "--mode",
        "direct",
        "--no-progress",
    ]
    assert main(args, llm=model.llm) == 0
    out = stream.getvalue()
    assert "generating script" not in out and "\r" not in out
    assert "[1] generate (direct): all checks passed" in out


# --- per-phase timings on the iteration ---------------------------------------------------


def test_generate_records_script_tests_and_checks_times(fake):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    result = generate("add", llm=model.llm, mode="direct")
    (it,) = result.iterations
    assert [name for name, _ in it.phase_times] == ["script", "tests", "checks"]
    assert all(secs >= 0 for _, secs in it.phase_times)
    assert sum(secs for _, secs in it.phase_times) <= it.duration_s + 0.01


def test_repair_round_records_tests_then_script_then_checks(fake):
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    result = generate("add", llm=model.llm, mode="direct")
    assert [n for n, _ in result.iterations[1].phase_times] == [
        "tests",
        "script",
        "checks",
    ]


def test_improve_records_script_and_tests_phases(fake):
    from .test_forge import EXTRA, IMPROVED

    model = fake(improve_script=fenced(IMPROVED), improve_tests=fenced(EXTRA))
    result = improve(FIXED, TESTS, goal="add sub", llm=model.llm, mode="direct")
    assert [n for n, _ in result.iterations[-1].phase_times] == [
        "script",
        "tests",
        "checks",
    ]


def test_error_iteration_records_only_the_phase_that_failed(fake):
    def boom(messages):
        raise RuntimeError("model exploded")

    from jaz.llm import MockLLM

    result = generate("add", llm=MockLLM(boom), mode="direct", max_iterations=1)
    it = result.iterations[0]
    assert it.error
    assert [n for n, _ in it.phase_times] == ["script"]


def test_timing_formats_cleanly():
    bare = Iteration(
        index=1, phase="generate", candidate=None, report=None, duration_s=3.0
    )
    assert bare.timing() == "3.0s"  # no phases recorded: no empty parens or colons
    multi = Iteration(
        index=1,
        phase="generate",
        candidate=None,
        report=None,
        duration_s=32.8,
        phase_times=[("script", 14.2), ("tests", 18.0), ("checks", 0.6)],
    )
    assert multi.timing() == "32.8s: script 14.2s, tests 18.0s, checks 0.6s"
    one = Iteration(
        index=1,
        phase="generate",
        candidate=None,
        report=None,
        duration_s=5.0,
        phase_times=[("script", 5.0)],
    )
    assert one.timing() == "5.0s: script 5.0s"


def test_final_summary_shows_the_breakdown_for_pass_fail_and_error(fake):
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
    )

    def route(messages):
        from .conftest import task_of

        if task_of(messages) == "repair_script":
            raise RuntimeError("model exploded")
        return model(messages)

    from jaz.llm import MockLLM

    result = generate("add", llm=MockLLM(route), mode="direct", max_iterations=2)
    text = result.summary()
    assert re.search(
        r"#1 generate \[direct\]: failed: pytest \(.*\ds: script .*\ds, tests .*\ds, checks .*\ds\)",
        text,
    )
    assert re.search(r"#2 repair \[direct\]: error: .*\(.*\ds: tests .*\ds\)", text)
    assert "()" not in text and ", )" not in text


def test_summary_of_a_hand_built_result_without_phases_is_unchanged():
    it = Iteration(
        index=1,
        phase="generate",
        candidate=Candidate("s", "t"),
        report=RunReport(checks=[]),
        duration_s=2.5,
    )
    text = ForgeResult(
        status="passed", iterations=[it], candidate=it.candidate
    ).summary()
    assert "#1 generate [agent]: all checks passed (2.5s)" in text


def test_cli_iteration_line_and_summary_have_the_breakdown(fake, tmp_path, capsys):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))
    main(
        ["generate", "add", "-o", str(tmp_path / "script.py"), "--mode", "direct"],
        llm=model.llm,
    )
    err = capsys.readouterr().err
    pat = r"\d+\.\ds: script \d+\.\ds, tests \d+\.\ds, checks \d+\.\ds"
    assert re.search(
        r"^\[1\] generate \(direct\): all checks passed \(" + pat + r"\)$",
        err,
        re.MULTILINE,
    )
    assert re.search(
        r"^  #1 generate \[direct\]: all checks passed \(" + pat + r"\)$",
        err,
        re.MULTILINE,
    )
