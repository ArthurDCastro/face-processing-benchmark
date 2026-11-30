"""Read NVIDIA driver information without importing PyTorch."""

import csv
import subprocess
from functools import cache


@cache
def nvidia_devices():
    fields = ("index", "uuid", "name", "driver_version")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"devices": [], "error": getattr(exc, "stderr", None) or getattr(exc, "stdout", None) or str(exc)}
    try:
        devices = [dict(zip(fields, row, strict=True))
                   for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True)]
    except ValueError:
        return {"devices": [], "error": "Unexpected nvidia-smi inventory format"}
    return {"devices": devices, "error": None}


def torch_cuda_info(torch):
    if torch.version.cuda is None:
        return {"build_cuda": None, "available": False, "architectures": [], "devices": []}
    cuda = torch.cuda
    info = {"build_cuda": torch.version.cuda, "available": cuda.is_available(),
            "architectures": [], "devices": []}
    if info["available"]:
        info["architectures"] = cuda.get_arch_list()
        for index in range(cuda.device_count()):
            device = cuda.get_device_properties(index)
            info["devices"].append({"index": index, "name": device.name,
                                    "capability": [device.major, device.minor],
                                    "memory_bytes": device.total_memory})
    return info
