"""Check terminal and persisted progress without running an experiment."""

import logging
import io
import re

import pytest

from face_processing_benchmark.evaluation.run_logging import Task, experiment_logging

TASK = Task(12, 500, "lfw_id_12", "portrait.jpg", "GrabCut", "C2", "Closed-Form Matting")
PREFIX = "[012/500] portrait.jpg (lfw_id_12) | GrabCut + Closed-Form Matting | Cropping"


@pytest.mark.parametrize("level", ("DEBUG", "INFO", "WARNING", "ERROR"))
def test_levels_and_format(level, capsys):
    with experiment_logging("E3", level) as run:
        run.start(500, 3)
        run.processing(TASK)
        run.logger.debug("Technical details")
        run.result(TASK, "ok", 245.12)
        run.result(TASK, "skipped_uniform", 12)
        run.result(TASK, "error", 30, stage="trimap", reason="No foreground seed")
        run.finish()
    lines = capsys.readouterr().err
    assert f"[E3] {PREFIX} | ERROR | 30 ms | trimap: No foreground seed" in lines
    assert ("SKIPPED_UNIFORM | 12 ms" in lines) is (level != "ERROR")
    assert (f"{PREFIX} | START" in lines) is (level in ("DEBUG", "INFO"))
    assert (f"{PREFIX} | OK | 245 ms" in lines) is (level in ("DEBUG", "INFO"))
    assert ("Technical details" in lines) is (level == "DEBUG")


def test_file_retains_progress_at_quiet_terminal_level(tmp_path, capsys):
    path = tmp_path / "execution.log"
    with experiment_logging("E1", "ERROR", path) as run:
        run.start(1, 1)
        run.processing(TASK)
        run.result(TASK, "ok", 245)
        run.finish()
    assert capsys.readouterr().err == ""
    lines = path.read_text()
    assert "[E1] INFO Starting experiment | 1 images | 1 configurations" in lines
    assert f"[E1] INFO {PREFIX} | OK | 245 ms" in lines
    assert "Completed | 1/1 configurations | 0 failures" in lines
    assert not run.logger.handlers


def test_interruption_records_active_task_and_flushes_file(tmp_path, capsys):
    path = tmp_path / "execution.log"
    with pytest.raises(KeyboardInterrupt), experiment_logging("E3", "INFO", path) as run:
        run.start(500, 2)
        run.processing(TASK)
        raise KeyboardInterrupt
    message = f"Interrupted | {PREFIX} | 0/1000 configurations"
    assert message in capsys.readouterr().err
    assert f"[E3] ERROR {message}" in path.read_text()
    assert not run.logger.handlers


def test_logger_does_not_change_root_configuration():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    with experiment_logging("E2") as run:
        run.loading("MODNet")
        run.loaded("MODNet", 100, error=None, device="cpu", fallback="CUDA unavailable")
    assert root.handlers == handlers
    assert root.level == level


def test_result_table_averages_repetitions_per_image(capsys):
    rows = [
        {"image_id": image, "model": "MBS", "status": "ok", "time": time}
        for image, time in (("a", 100), ("a", 300), ("b", 400))
    ]
    quality = [{"model": "MBS", "status": "ok", "iou": 0.75}]
    with experiment_logging("E2") as run:
        run.result_table(rows, quality, ("model",), "time", (("iou", "Mean IoU"),))
    result = capsys.readouterr().err
    assert "Results summary" in result
    assert next(line for line in result.splitlines() if line.startswith("MBS")).split() == [
        "MBS", "2", "0.80", "300.00", "0.7500",
    ]


def test_terminal_colors_and_total_time_leave_file_plain(monkeypatch, tmp_path):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr("sys.stderr", stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    path = tmp_path / "execution.log"
    with experiment_logging("E2", path=path) as run:
        task = Task(5, 20, "id", "portrait.jpg", "MBS", "C0", overall=(5, 80))
        run.processing(task)
        run.result(task, "ok", 20)
        run.logger.warning("Warning")
        run.logger.error("Error")
        run.finish()

    terminal = stream.getvalue()
    assert "[E2] [05/20] portrait.jpg" in terminal
    assert "\x1b[32m[E2] [05/20]" in terminal
    assert "\x1b[33m[E2] Warning" in terminal
    assert "\x1b[31m[E2] Error" in terminal
    assert re.search(r"\x1b\[1m\[E2\] \[05/80\]  \d+:\d{2}:\d{2}\x1b\[0m$", terminal.rstrip())
    assert "Total time:" in terminal
    assert "\x1b[" not in path.read_text()
