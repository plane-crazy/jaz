"""Live progress: the ``on_phase`` callback and the CLI status line."""

from __future__ import annotations

import io
import threading
import time

import pytest

from jaz.forge import PhaseEvent, generate, improve
from jaz.forge._cli import main
from jaz.forge._progress import ProgressDisplay

from .conftest import BUGGY, FIXED, TESTS, fenced, ret


class FakeTTY(io.StringIO):
    def __init__(self, tty: bool = True) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def alive_progress_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "jaz-forge-progress"]


# --- on_phase callback ------------------------------------------------------------------


def collect():
    events: list[PhaseEvent] = []
    return events, events.append


def test_generate_phase_events_in_order(fake):
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    events, cb = collect()
    result = generate("add", llm=model.llm, mode="direct", on_phase=cb)
    assert result.passed
    labels = [e.label for e in events]
    # round 1: script, tests, checks...
    assert labels[0] == "generating script" and labels[1] == "generating tests"
    first_round_end = labels.index("repairing tests (after failed pytest)")
    checks = labels[2:first_round_end]
    assert checks[0] == "running checks" and "running checks (smoke)" in checks
    assert "running checks (pytest)" in checks and "running checks (syntax)" in checks
    # round 2: repair tests, repair script, checks again
    assert labels[first_round_end + 1] == "repairing script (after failed pytest)"
    assert "running checks (pytest)" in labels[first_round_end + 2 :]
    assert [(e.iteration, e.max_iterations) for e in events[:2]] == [(1, 10), (1, 10)]
    assert events[first_round_end].iteration == 2
    assert {e.mode for e in events} == {"direct"}
    assert str(events[0]) == "[1/10] generating script (direct)"


def test_generate_agent_mode_reports_agent(fake):
    model = fake(write_script=ret(FIXED), write_tests=ret(TESTS))
    events, cb = collect()
    generate("add", llm=model.llm, mode="agent", on_phase=cb)
    assert {e.mode for e in events} == {"agent"}
    assert [e.label for e in events][:2] == ["generating script", "generating tests"]


def test_improve_phase_events(fake):
    from .test_forge import EXTRA, IMPROVED

    model = fake(improve_script=fenced(IMPROVED), improve_tests=fenced(EXTRA))
    events, cb = collect()
    result = improve(
        FIXED, TESTS, goal="add sub", llm=model.llm, mode="direct", on_phase=cb
    )
    assert result.passed
    labels = [e.label for e in events]
    assert labels[0] == "improving script"
    assert labels[1] == "writing new tests"
    assert any(lbl.startswith("running checks") for lbl in labels[2:])


def test_improve_without_tests_reports_characterization(fake):
    from .test_forge import EXTRA, IMPROVED

    model = fake(
        characterize=fenced(TESTS),
        improve_script=fenced(IMPROVED),
        improve_tests=fenced(EXTRA),
    )
    events, cb = collect()
    improve(FIXED, goal="add sub", llm=model.llm, mode="direct", on_phase=cb)
    assert events[0].label == "writing characterization tests"


def test_a_failing_phase_callback_does_not_break_the_run(fake):
    model = fake(write_script=fenced(FIXED), write_tests=fenced(TESTS))

    def boom(event):
        raise RuntimeError("display broke")

    assert generate("add", llm=model.llm, mode="direct", on_phase=boom).passed


def test_check_names_are_announced_in_run_order():
    from jaz.forge import run_checks

    seen: list[str] = []
    run_checks(FIXED, TESTS, on_check=seen.append)
    assert seen[:3] == ["syntax", "smoke", "pytest"]


# --- ProgressDisplay --------------------------------------------------------------------


def test_tty_draws_ascii_spinner_with_phase_and_timer():
    stream = FakeTTY(tty=True)
    now = [100.0]
    d = ProgressDisplay(stream, clock=lambda: now[0])
    d.start()
    try:
        d.update(PhaseEvent(1, 5, "direct", "generating script"))
        now[0] = 114.2
        d._frame += 1
        d._draw()
    finally:
        d.stop()
    out = stream.getvalue()
    assert "| [1/5] generating script (direct)... 0.0s" in out
    assert "/ [1/5] generating script (direct)... 14.2s" in out
    assert "\r" in out
    out.encode("ascii")  # plain ASCII only
    assert not d.running


def test_status_line_is_cleared_before_permanent_output_and_on_stop():
    stream = FakeTTY(tty=True)
    with ProgressDisplay(stream) as d:
        d.update(PhaseEvent(1, 5, "direct", "generating script"))
        drawn = d._drawn
        assert drawn > 0
        d.print("[1] generate (direct): all checks passed (1.0s)")
        assert d._drawn == 0
    out = stream.getvalue()
    assert "\r" + " " * drawn + "\r" in out
    assert "[1] generate (direct): all checks passed (1.0s)\n" in out
    # nothing but blanks/returns is left after the last permanent line
    assert not d.running and not alive_progress_threads()


def test_background_thread_redraws_and_stops_on_normal_exit():
    stream = FakeTTY(tty=True)
    with ProgressDisplay(stream, interval=0.02) as d:
        d.update(PhaseEvent(2, 5, "agent", "repairing script"))
        assert d.running
        time.sleep(0.15)
        assert stream.getvalue().count("\r") >= 3  # thread kept redrawing
    assert not d.running
    assert not alive_progress_threads()


def test_thread_is_stopped_on_exception_and_keyboard_interrupt():
    for exc in (RuntimeError("boom"), KeyboardInterrupt()):
        stream = FakeTTY(tty=True)
        with pytest.raises(type(exc)), ProgressDisplay(stream, interval=0.02) as d:
            d.update(PhaseEvent(1, 5, "direct", "generating script"))
            raise exc
        assert not d.running
        assert stream.getvalue().endswith("\r")  # line wiped
    assert not alive_progress_threads()


def test_non_tty_prints_finished_phase_lines_and_never_carriage_returns():
    stream = FakeTTY(tty=False)
    now = [0.0]
    with ProgressDisplay(stream, clock=lambda: now[0]) as d:
        assert not d.live and not d.running
        d.update(PhaseEvent(1, 5, "direct", "generating script"))
        d.update(PhaseEvent(1, 5, "direct", "generating script"))  # repeat: same phase
        now[0] = 14.2
        d.update(PhaseEvent(1, 5, "direct", "generating tests"))
        now[0] = 32.2
        d.update(PhaseEvent(1, 5, "direct", "running checks"))
        d.update(PhaseEvent(1, 5, "direct", "running checks (pytest)"))  # same phase
        now[0] = 32.8
        d.finish_iteration()
        d.print("[1] generate (direct): all checks passed (32.8s)")
    out = stream.getvalue()
    assert "\r" not in out
    assert out == (
        "  [1/5] generating script (direct): 14.2s\n"
        "  [1/5] generating tests (direct): 18.0s\n"
        "  [1/5] running checks (direct): 0.6s\n"
        "[1] generate (direct): all checks passed (32.8s)\n"
    )


def test_disabled_display_writes_nothing():
    stream = FakeTTY(tty=True)
    with ProgressDisplay(stream, enabled=False) as d:
        d.update(PhaseEvent(1, 5, "direct", "generating script"))
    assert stream.getvalue() == ""


def test_long_line_is_truncated_to_terminal_width(monkeypatch):
    monkeypatch.setattr(
        "shutil.get_terminal_size",
        lambda fallback=(80, 24): __import__("os").terminal_size((30, 24)),
    )
    stream = FakeTTY(tty=True)
    d = ProgressDisplay(stream)
    d.start()
    try:
        d.update(
            PhaseEvent(1, 5, "direct", "repairing script (after failed smoke, pytest)")
        )
        assert d._drawn <= 29
    finally:
        d.stop()


def test_non_ascii_labels_are_replaced_not_raised():
    stream = FakeTTY(tty=True)
    with ProgressDisplay(stream) as d:
        d.update(PhaseEvent(1, 5, "direct", "generating \u2713"))
    stream.getvalue().encode("ascii")


# --- CLI integration --------------------------------------------------------------------


def test_cli_non_tty_output_has_no_spinner_frames(fake, tmp_path, capsys):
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
    assert "[1] generate (direct): all checks passed" in err
    assert not alive_progress_threads()


def test_cli_live_display_leaves_clean_scrollback(fake, tmp_path, monkeypatch):
    stream = FakeTTY(tty=True)
    monkeypatch.setattr("sys.stderr", stream)
    model = fake(
        write_script=fenced(BUGGY),
        write_tests=fenced(TESTS),
        repair_tests=fenced(TESTS),
        repair_script=fenced(FIXED),
    )
    code = main(
        ["generate", "add", "-o", str(tmp_path / "script.py"), "--mode", "direct"],
        llm=model.llm,
    )
    assert code == 0
    out = stream.getvalue()
    assert "\r" in out  # spinner frames were drawn
    # Simulate the terminal: apply \r overwrites and check the visible lines are clean.
    visible = []
    for chunk in out.split("\n"):
        visible.append(chunk.split("\r")[-1] if not chunk.endswith("\r") else "")
    text = "\n".join(v for v in visible)
    assert "[1] generate (direct): failed: pytest" in text
    assert "[2] repair (direct): all checks passed" in text
    # the spinner itself is wiped, but each finished phase stays as a permanent line
    assert "generating script (direct): " in text
    assert "generating script (direct)..." not in text
    assert not alive_progress_threads()


def test_cli_no_progress_flag_disables_display(fake, tmp_path, monkeypatch):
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
    assert "\r" not in stream.getvalue()


def test_cli_stops_display_when_the_run_raises(fake, tmp_path, monkeypatch):
    stream = FakeTTY(tty=True)
    monkeypatch.setattr("sys.stderr", stream)
    import jaz.forge._cli as cli

    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "generate", boom)
    model = fake(write_script=fenced(FIXED))
    with pytest.raises(RuntimeError, match="kaboom"):
        main(["generate", "add", "-o", str(tmp_path / "script.py")], llm=model.llm)
    assert not alive_progress_threads()
