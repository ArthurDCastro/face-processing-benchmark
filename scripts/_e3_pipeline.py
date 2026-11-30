"""Demand-driven preparation in a separate process."""

from contextlib import contextmanager
from multiprocessing import get_context


@contextmanager
def preparation_process(target, *args):
    context = get_context("spawn")
    requests, sender = context.Pipe(duplex=False)
    receiver, replies = context.Pipe(duplex=False)
    worker = context.Process(target=target, args=(requests, replies, *args),
                             name="e3-preparation", daemon=True)
    try:
        worker.start()
        requests.close()
        replies.close()
        yield sender, receiver
        sender.send(None)
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"E3 preparation process exited with status {worker.exitcode}")
    finally:
        if worker.pid is not None and worker.is_alive():
            worker.terminate()
            worker.join()
        for connection in (requests, sender, receiver, replies):
            connection.close()


def receive(connection):
    try:
        kind, data = connection.recv()
    except EOFError as exc:
        raise RuntimeError("E3 preparation process ended before sending results") from exc
    if kind == "error":
        raise RuntimeError(f"E3 preparation failed: {data}")
    return kind, data


def prepared_window(samples, capacity, sender, receiver, *, on_prefill=None):
    """Fill once, then provide one ready item and admit one replacement."""
    source = iter(samples)
    ready = []
    remaining = 0

    def schedule():
        nonlocal remaining
        item = next(source, None)
        if item is not None:
            sender.send(item)
            remaining += 1

    for _ in range(capacity):
        schedule()
    for index in range(1, remaining + 1):
        ready.append(receive(receiver)[1])
        if on_prefill is not None:
            on_prefill(index, remaining, ready[-1])
    for item in ready:
        remaining -= 1
        yield item
        schedule()
    while remaining:
        item = receive(receiver)[1]
        remaining -= 1
        yield item
        schedule()


class PreparationWindow:
    """Keep credits tied to photos until the consumer releases them."""

    def __init__(self, samples, capacity, sender, receiver, on_prefill):
        from collections import deque

        self.source = iter(samples)
        self.sender = sender
        self.receiver = receiver
        self.in_transit = 0
        self.ready = deque()
        for _ in range(capacity):
            self.release()
        total = self.in_transit
        for index in range(1, total + 1):
            self.in_transit -= 1
            item = receive(receiver)[1]
            self.ready.append(item)
            on_prefill(index, total, item)

    def release(self):
        item = next(self.source, None)
        if item is not None:
            self.sender.send(item)
            self.in_transit += 1

    def take(self, *, block):
        if self.ready:
            return self.ready.popleft()
        if self.in_transit and (block or self.receiver.poll()):
            self.in_transit -= 1
            return receive(self.receiver)[1]
        return None
