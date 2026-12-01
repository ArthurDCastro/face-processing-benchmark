"""Run method groups in isolated processes with one journal writer."""

import logging
import re
from collections import deque
from multiprocessing import get_context
from multiprocessing.connection import wait

from face_processing_benchmark.evaluation.run_logging import counter


class RemoteStore:
    def __init__(self, connection, transport_lock=None):
        self.connection = connection
        self.transport_lock = transport_lock

    def call(self, operation, *args):
        if self.transport_lock is None:
            self.connection.send(("store", (operation, args)))
        else:
            with self.transport_lock:
                self.connection.send(("store", (operation, args)))
        return self.connection.recv()

    def get(self, key):
        return self.call("get", key)

    def set(self, key, value):
        self.call("set", key, value)

    def save(self, *args):
        self.call("save", *args)

    def save_many(self, *args):
        self.call("save_many", *args)


class Relay(logging.Handler):
    def __init__(self, connection, transport_lock):
        super().__init__()
        self.connection = connection
        self.transport_lock = transport_lock

    def emit(self, record):
        with self.transport_lock:
            self.connection.send(("log", (record.levelno, record.getMessage(),
                                          getattr(record, "completed_stage", False))))


def run_method_workers(target, jobs, store, log, register_refiner, *, slots=1, can_overlap=None, progress_base=0):
    context = get_context("spawn")
    processes = {}
    active = {}
    started = set()
    waiting = deque(jobs.items())

    def launch(name, args):
        parent, child = context.Pipe()
        process = context.Process(target=target, args=(child, *args), name=f"e2-{name}")
        processes[parent] = process
        try:
            process.start()
        finally:
            child.close()
        active[parent] = name
        log.logger.info("%s | WORKER START | PID=%s", name, process.pid)

    def fill_slots():
        while waiting and len(active) < slots:
            if active and (waiting[0][0] == "birefnet_portrait" or can_overlap is not None and not can_overlap()):
                break
            launch(*waiting.popleft())

    try:
        fill_slots()
        while active:
            for connection in wait(list(active)):
                name = active[connection]
                try:
                    event, data = connection.recv()
                except EOFError as exc:
                    raise RuntimeError(f"{name} worker exited before reporting completion") from exc
                if event == "store":
                    operation, args = data
                    connection.send(getattr(store, operation)(*args))
                elif event == "log":
                    level, message, completed = data
                    match = re.match(r"^\[(\d+)/(\d+)\] (?=\[\d+/\d+\])", message)
                    if match:
                        index, total = map(int, match.groups())
                        started.add((name, index))
                        message = f"{counter(progress_base + len(started), total)} {message[match.end():]}"
                        if message.endswith(" | START"):
                            log.active = message
                    log.logger.log(level, "%s", message, extra={"completed_stage": completed})
                elif event == "refiner":
                    register_refiner(*data)
                    connection.send(None)
                elif event == "done":
                    completed, failures = data
                    log.completed += completed
                    log.failures += failures
                    process = processes[connection]
                    process.join()
                    if process.exitcode:
                        raise RuntimeError(f"{process.name} exited with status {process.exitcode}")
                    del active[connection]
                    fill_slots()
                elif event == "error":
                    raise RuntimeError(f"{name} worker failed: {data}")
    finally:
        log.active = None
        for connection, process in processes.items():
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
            connection.close()
