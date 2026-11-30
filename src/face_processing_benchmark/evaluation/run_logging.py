"""Operational logging shared by experiment runners."""

import logging
import os
import re
from contextlib import contextmanager
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
CONDITIONS = {"C0": "Original", "C1": "Padding", "C2": "Cropping"}
PROGRESS_PREFIX = re.compile(r"^(\[[^\]]+\]) (\[\d+/\d+\]) (?=\[\d+/\d+\])")


def counter(index: int, total: int) -> str:
    return f"[{index:0{len(str(total))}d}/{total}]"


def clock_time(elapsed: float) -> str:
    minutes, seconds = divmod(int(elapsed), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class Task:
    index: int
    total: int
    image_id: str
    filename: str
    method: str
    condition: str
    refinement: str | None = None
    overall: tuple[int, int] | None = None

    def __str__(self) -> str:
        method = f"{self.method} + {self.refinement}" if self.refinement else self.method
        condition = CONDITIONS.get(self.condition, self.condition)
        prefix = f"{counter(*self.overall)} " if self.overall else ""
        return f"{prefix}{counter(self.index, self.total)} {self.filename} ({self.image_id}) | {method} | {condition}"


class TerminalFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage() if getattr(record, "child_output", False) else super().format(record)
        message = PROGRESS_PREFIX.sub(r"\1 ", message, count=1)
        if record.levelno >= logging.ERROR:
            color = 31
        elif record.levelno >= logging.WARNING:
            color = 33
        elif getattr(record, "completed_stage", False):
            color = 32
        else:
            return message
        return f"\x1b[{color}m{message}\x1b[0m"


class TerminalProgress(logging.StreamHandler):
    """Keep an interactive status line below ordinary log messages."""

    def __init__(self, experiment: str, run: "RunLog") -> None:
        super().__init__()
        self.experiment = experiment
        self.run = run
        self.progress = None
        self.dashboard = None
        self.stop = Event()
        self.refresh = Thread(target=self.tick, daemon=True)

    def footer(self) -> str:
        if self.dashboard is not None:
            return self.dashboard()
        return f"\x1b[1m[{self.experiment}] {self.progress}  {clock_time(self.run.elapsed)}\x1b[0m"

    def tick(self) -> None:
        while not self.stop.wait(1):
            with self.lock:
                try:
                    self.stream.write("\r\x1b[2K" + self.footer())
                    self.flush()
                except (OSError, ValueError):
                    return

    def emit(self, record: logging.LogRecord) -> None:
        try:
            match = PROGRESS_PREFIX.match(f"[{self.experiment}] {record.getMessage()}")
            ready = self.dashboard is not None or match is not None or self.progress is not None
            first = ready and self.refresh.ident is None
            clear = "\r\x1b[2K" if ready and not first else ""
            if match:
                self.progress = match[2]
            footer = self.footer() if ready else ""
            self.stream.write(f"{clear}{self.format(record)}\n{footer}")
            self.flush()
            if first:
                self.refresh.start()
        except (OSError, ValueError):
            self.handleError(record)

    def close(self) -> None:
        running = not self.stop.is_set() and self.refresh.ident is not None
        self.stop.set()
        if running:
            self.refresh.join()
            try:
                self.stream.write("\r\x1b[2K" + self.footer() + "\n")
                self.flush()
            except (OSError, ValueError):
                pass
        super().close()


class RunLog:
    """Report progress without configuring root or library loggers."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self.started = perf_counter()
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

    def model_finished(self, name: str, elapsed: float, images: int) -> None:
        if images:
            self.logger.info(
                "%s | MODEL COMPLETE | %d images | Total: %s | Mean/image: %.0f ms",
                name, images, clock_time(elapsed), 1000 * elapsed / images,
                extra={"completed_stage": True},
            )

    def result_table(self, timing_rows, quality_rows, groups, time_field, metrics) -> None:
        """Summarize recorded results, giving each image equal weight in mean times."""
        timings = defaultdict(dict)
        quality = defaultdict(dict)
        labels = {}
        for row in timing_rows:
            key = tuple(row[field] for field in groups)
            labels[key] = None
            value = row.get(time_field)
            if row["status"] in ("ok", "skipped_uniform") and value is not None:
                total, count = timings[key].get(row["image_id"], (0, 0))
                timings[key][row["image_id"]] = total + value, count + 1
        for row in quality_rows:
            key = tuple(row[field] for field in groups)
            labels[key] = None
            if row["status"] in ("ok", "skipped_uniform"):
                for field, _ in metrics:
                    value = row.get(field)
                    if value is not None:
                        total, count = quality[key].get(field, (0, 0))
                        quality[key][field] = total + value, count + 1

        header = ("Model / condition", "Images", "Total (s)", "Mean/image (ms)",
                  *(label for _, label in metrics))
        rows = []
        for key in labels:
            values = timings[key].values()
            count = len(values)
            total = sum(value for value, _ in values)
            mean = sum(value / samples for value, samples in values) / count if count else None
            means = []
            for field, _ in metrics:
                value, samples = quality[key].get(field, (0, 0))
                means.append(f"{value / samples:.4f}" if samples else "—")
            rows.append((" / ".join(key), str(count), f"{total / 1000:.2f}" if count else "—",
                         f"{mean:.2f}" if mean is not None else "—", *means))
        if not rows:
            return
        columns = tuple(zip(header, *rows, strict=True))
        widths = [max(map(len, column)) for column in columns]
        lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
                 for row in (header, *rows)]
        self.logger.info("Results summary\n%s", "\n".join(lines))

    def loaded(
        self, name: str, elapsed_ms: float, *, error: str | None, device: str | None = None,
        fallback: str | None = None,
    ) -> None:
        if error is not None:
            self.logger.error("%s | LOAD ERROR | %.0f ms | %s", name, elapsed_ms, error)
        else:
            self.logger.info("%s | LOAD OK | %.0f ms", name, elapsed_ms,
                             extra={"completed_stage": True})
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
            self.logger.log(logging.DEBUG if quiet else logging.INFO, "%s | OK | %s", label, elapsed,
                            extra={"completed_stage": True})
        elif status == "error":
            self.failures += 1
            self.logger.error(
                "%s | ERROR | %s | %s: %s", label, elapsed,
                stage or "processing", reason or "Unknown failure",
            )
        else:
            self.logger.log(logging.DEBUG if quiet else logging.WARNING, "%s | %s | %s",
                            label, status.upper(), elapsed)

    @property
    def elapsed(self) -> float:
        return perf_counter() - self.started

    def finish(self) -> None:
        self.logger.info(
            "Completed | %d/%d configurations | %d failures | Total time: %.2f s",
            self.completed, self.total, self.failures, self.elapsed,
            extra={"completed_stage": True},
        )

    def interrupted(self) -> None:
        self.logger.error(
            "Interrupted | %s | %d/%d configurations | %d failures | Total time: %.2f s",
            self.active or "Between tasks", self.completed, self.total, self.failures, self.elapsed,
        )


@contextmanager
def experiment_logging(experiment: str, level: str = "INFO", path: Path | None = None):
    logger = logging.Logger(f"face_processing_benchmark.{experiment}")
    verbosity = getattr(logging, level)
    logger.setLevel(min(verbosity, logging.INFO) if path is not None else verbosity)
    run = RunLog(logger)
    terminal = logging.StreamHandler()
    if terminal.stream.isatty() and "NO_COLOR" not in os.environ:
        terminal = TerminalProgress(experiment, run)
        formatter = TerminalFormatter
    else:
        formatter = logging.Formatter
    terminal.setLevel(verbosity)
    severity = "%(levelname)s " if os.environ.get("FPB_LOG_RELAY") == "1" else ""
    terminal.setFormatter(formatter(f"{severity}[{experiment}] %(message)s"))
    logger.addHandler(terminal)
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
        logger.error("Aborted | %s | %s | Total time: %.2f s",
                     run.active or "Between tasks", exc, run.elapsed)
        raise
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
