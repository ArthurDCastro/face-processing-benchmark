"""Check terminal and persisted progress without running an experiment."""

import logging

import pytest

from face_processing_benchmark.evaluation.run_logging import Task, experiment_logging

TASK = Task(12, 500, "lfw_id_12", "portrait.jpg", "GrabCut", "C2", "Closed-Form Matting")
PREFIX = "[12/500] portrait.jpg (lfw_id_12) | GrabCut + Closed-Form Matting | Cropping"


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
