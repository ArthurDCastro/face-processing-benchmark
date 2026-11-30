"""Capture the software, hardware and source identity of an E2 run."""

import hashlib
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import run

from _benchmark_threads import THREAD_VARIABLES
from _e2_results import fingerprint
from create_test_samples import raw_file


def environment(root: Path) -> dict:
    versions = {}
    for package in (
        "numpy", "opencv-python-headless", "opencv-python", "torch", "torchvision", "transformers",
        "dlib", "onnxruntime", "onnxruntime-gpu", "pymatting", "numba", "scipy", "timm", "kornia",
        "einops", "safetensors", "huggingface-hub", "pillow", "pyyaml", "psutil",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    cpu, ram = platform.processor() or platform.machine(), None
    cpuinfo, meminfo = Path("/proc/cpuinfo"), Path("/proc/meminfo")
    if cpuinfo.is_file():
        cpu = next(
            (line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
             if line.startswith("model name")),
            cpu,
        )
    if meminfo.is_file():
        ram = int(meminfo.read_text().splitlines()[0].split()[1]) / 1024

    files = sorted((root / "src/face_processing_benchmark").rglob("*.py"))
    files.extend(sorted(path for path in (root / "scripts").glob("*.py")
                        if not path.name.startswith("test_")))
    code = hashlib.sha256()
    for path in files:
        code.update(path.relative_to(root).as_posix().encode())
        code.update(hashlib.sha256(path.read_bytes()).digest())
    try:
        git = run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
        commit = git.stdout.strip() if git.returncode == 0 else None
    except OSError:
        commit = None
    return {
        "git_commit": commit, "os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
        "ram_mib": ram, "python": sys.version, "packages": versions, "source_sha256": code.hexdigest(),
        "thread_environment": {key: os.environ.get(key) for key in THREAD_VARIABLES},
    }


def input_identity(samples, dataset_root, dataset):
    entries = []
    for image_id, *paths in samples:
        pair = []
        for value in paths:
            try:
                path = raw_file(dataset_root, dataset, value)
                stat = path.stat()
                pair.append((value, stat.st_size, stat.st_mtime_ns))
            except (OSError, ValueError):
                pair.append((value, None, None))
        entries.append((image_id, pair))
    return fingerprint(entries)
