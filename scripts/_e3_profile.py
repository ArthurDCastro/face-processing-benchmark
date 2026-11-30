"""Optional E3 wall-time and process resource sampling."""

import os
from pathlib import Path
from time import perf_counter


def resources():
    values = {"pid": os.getpid()}
    for path, labels in (
        ("/proc/self/status", {"Threads": "os_threads", "VmRSS": "rss_kib", "VmSwap": "process_swap_kib"}),
        ("/proc/meminfo", {"SwapTotal": "system_swap_total_kib", "SwapFree": "system_swap_free_kib"}),
    ):
        try:
            for line in Path(path).read_text().splitlines():
                key, _, value = line.partition(":")
                if key in labels:
                    values[labels[key]] = int(value.split()[0])
        except OSError:
            continue
    return values


def native_libraries():
    try:
        maps = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return []
    return sorted({Path(line.rsplit(maxsplit=1)[-1]).name for line in maps if "/" in line
                   and any(name in line.lower() for name in (
                       "openblas", "libmkl", "libgomp", "libiomp", "libomp", "tbb", "onnxruntime",
                   ))})


class Timings:
    def __init__(self):
        self.values = {}

    def call(self, stage, operation, *args, **kwargs):
        started = perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            self.values[stage] = self.values.get(stage, 0.0) + (perf_counter() - started) * 1000
