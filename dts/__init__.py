"""Shared helpers for the Distributed Training at Scale code samples.

Everything a script needs that is not the idea being taught lives here:
describing the machine, timing GPU work correctly, and writing a result
file the book can read.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GB = 2**30


def gpu_count() -> int:
    return torch.cuda.device_count()


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def total_memory_bytes(index: int = 0) -> int:
    """Memory one GPU can use. On unified-memory machines this is system RAM."""
    if torch.cuda.is_available():
        return torch.cuda.mem_get_info(index)[1]
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def machine_tag() -> str:
    """Short folder name for this machine's results, for example nvidia-a100-sxm4-80gb."""
    tag = os.environ.get("DTS_MACHINE") or gpu_name()
    return re.sub(r"[^a-z0-9]+", "-", tag.lower()).strip("-")


def sync() -> None:
    """GPU calls return before the work finishes. Wait for every GPU before reading a clock."""
    for index in range(gpu_count()):
        torch.cuda.synchronize(index)


class timer:
    """Time a block in milliseconds, counting only GPU work that has finished.

        with timer() as t:
            out = model(ids)
        print(t.ms)
    """

    def __enter__(self):
        sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.ms = (time.perf_counter() - self.start) * 1000.0


def environment() -> dict:
    return {
        "gpu": gpu_name(),
        "gpu_count": gpu_count(),
        "memory_gb": round(total_memory_bytes() / GB, 1),
        "arch": platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }


def save_result(chapter: str, name: str, payload: dict) -> Path:
    """Write results/<machine>/<chapter>/<name>.json. The book reads numbers from here."""
    path = RESULTS / machine_tag() / chapter / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"env": environment(), **payload}, indent=2) + "\n")
    return path
