"""Operational logging shared by experiment runners."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
CONDITIONS = {"C0": "Original", "C1": "Padding", "C2": "Cropping"}


@dataclass(frozen=True)
class Task:
    index: int
    total: int
    image_id: str
    filename: str
    method: str
    condition: str
    refinement: str | None = None

    def __str__(self) -> str:
        method = f"{self.method} + {self.refinement}" if self.refinement else self.method
        condition = CONDITIONS.get(self.condition, self.condition)
        return f"[{self.index}/{self.total}] {self.filename} ({self.image_id}) | {method} | {condition}"


class RunLog:
    """Report progress without configuring root or library loggers."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self.active: Task | str | None = None
        self.total = 0
        self.completed = 0
        self.failures = 0

    def start(self, images: int, configurations: int, *, repetitions: int = 1) -> None:
        self.total = images * configurations * repetitions
        self.logger.info("Starting experiment | %d images | %d configurations", images, configurations)
        if repetitions > 1:
            self.logger.info("Repetitions per combination: %d", repetitions)

    def loading(self, name: str) -> None:
        self.active = name
        self.logger.info("%s | LOAD START", name)

    def loaded(
        self, name: str, elapsed_ms: float, *, error: str | None, device: str | None = None,
        fallback: str | None = None,
    ) -> None:
        if error is not None:
            self.logger.error("%s | LOAD ERROR | %.0f ms | %s", name, elapsed_ms, error)
        else:
            self.logger.info("%s | LOAD OK | %.0f ms", name, elapsed_ms)
        if fallback:
            self.logger.warning("%s | Selected %s | %s", name, device, fallback)
        elif device:
            self.logger.debug("%s | Device: %s", name, device)
        self.active = None

    def processing(self, task: Task) -> None:
        self.active = task
        # At INFO, identify work before potentially blocking reads or inference.
        self.logger.info("%s | START", task)

    def result(
        self, task: Task, status: str, elapsed_ms: float | None, *,
        stage: str | None = None, reason: str | None = None,
        quiet: bool = False, repetition: int | None = None,
    ) -> None:
        self.completed += 1
        elapsed = f"{elapsed_ms:.0f} ms" if elapsed_ms is not None else "unavailable"
        label = f"{task} | repetition {repetition}" if repetition is not None else task
        if status == "ok":
            self.logger.log(logging.DEBUG if quiet else logging.INFO, "%s | OK | %s", label, elapsed)
        elif status == "error":
            self.failures += 1
            self.logger.error(
                "%s | ERROR | %s | %s: %s", label, elapsed,
                stage or "processing", reason or "Unknown failure",
            )
        else:
            self.logger.log(logging.DEBUG if quiet else logging.WARNING, "%s | %s | %s",
                            label, status.upper(), elapsed)

    def finish(self) -> None:
        self.logger.info(
            "Completed | %d/%d configurations | %d failures",
            self.completed, self.total, self.failures,
        )

    def interrupted(self) -> None:
        self.logger.error(
            "Interrupted | %s | %d/%d configurations | %d failures",
            self.active or "Between tasks", self.completed, self.total, self.failures,
        )


@contextmanager
def experiment_logging(experiment: str, level: str = "INFO", path: Path | None = None):
    logger = logging.Logger(f"face_processing_benchmark.{experiment}")
    verbosity = getattr(logging, level)
    logger.setLevel(min(verbosity, logging.INFO) if path is not None else verbosity)
    terminal = logging.StreamHandler()
    terminal.setLevel(verbosity)
    terminal.setFormatter(logging.Formatter(f"[{experiment}] %(message)s"))
    logger.addHandler(terminal)
    run = RunLog(logger)
    try:
        if path is not None:
            file = logging.FileHandler(path, encoding="utf-8")
            file.setLevel(min(verbosity, logging.INFO))
            file.setFormatter(logging.Formatter(f"%(asctime)s [{experiment}] %(levelname)s %(message)s"))
            logger.addHandler(file)
        yield run
    except KeyboardInterrupt:
        run.interrupted()
        raise
    except Exception as exc:
        logger.error("Aborted | %s | %s", run.active or "Between tasks", exc)
        raise
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
