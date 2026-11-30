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


class PaddingCache:
    """Cache only the blurred background bands, with a fixed budget per block."""

    def __init__(self, limit_bytes):
        self.limit_bytes = limit_bytes
        self.used_bytes = 0
        self.bands = {}

    def restore(self, key, image, shape):
        if key not in self.bands:
            return None
        import numpy as np

        from face_processing_benchmark.methods.alignment.affine import warp_rgb

        output = warp_rgb(image, np.asarray(shape["matrix"]), tuple(shape["output_size"]))
        for y, x, pixels in self.bands[key]:
            output[y, x] = pixels
        return output

    def retain(self, key, image, shape):
        if image is None or key in self.bands or not shape.get("rectangular_coverage"):
            return
        left, top, right, bottom = shape["valid_bounds"]
        h, w = image.shape[:2]
        size = (w * h - (right - left) * (bottom - top)) * image.shape[2] * image.itemsize
        if self.used_bytes + size > self.limit_bytes:
            return
        sections = (
            (slice(top), slice(None)), (slice(bottom, None), slice(None)),
            (slice(top, bottom), slice(left)), (slice(top, bottom), slice(right, None)),
        )
        self.bands[key] = [(y, x, image[y, x].copy()) for y, x in sections if image[y, x].size]
        self.used_bytes += size
