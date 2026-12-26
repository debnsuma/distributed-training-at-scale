"""How fast can data move? Time real copies between GPUs, and between a GPU and the host.

A link's speed is a budget. Every method in this book that splits work across GPUs
spends from it, so measure it before trusting any of them.
"""

import torch

from dts import GB, gpu_count, save_result, timer

BUFFER_BYTES = 256 * 2**20  # 256 MB: large enough that start-up costs do not matter
WARMUP, REPEATS = 3, 10


def buffer(where):
    """A block of bytes on a GPU, or in host memory that is pinned so the GPU can reach it."""
    if where == "host":
        return torch.empty(BUFFER_BYTES, dtype=torch.uint8).pin_memory()
    return torch.empty(BUFFER_BYTES, dtype=torch.uint8, device=f"cuda:{where}")


def copy_rate(src, dst) -> float:
    """GB per second when copying from src to dst. Each is a GPU index or "host"."""
    a, b = buffer(src), buffer(dst)
    for _ in range(WARMUP):  # the first copies pay one-time setup costs
        b.copy_(a)  # not timed
    with timer() as t:  # waits for every GPU before and after
        for _ in range(REPEATS):
            b.copy_(a)
    return BUFFER_BYTES * REPEATS / GB / (t.ms / 1000)


n = gpu_count()
host_to_gpu = copy_rate("host", 0)
gpu_to_host = copy_rate(0, "host")
print(f"host -> gpu0: {host_to_gpu:6.1f} GB/s")
print(f"gpu0 -> host: {gpu_to_host:6.1f} GB/s")

matrix = []
if n > 1:
    print("\ncopy speed between each pair of GPUs, GB/s (row sends, column receives)")
    print("      " + " ".join(f"gpu{j:<4}" for j in range(n)))
    for i in range(n):
        row = [None if i == j else copy_rate(i, j) for j in range(n)]
        matrix.append(row)
        print(f"gpu{i}  " + " ".join("    -  " if v is None else f"{v:6.1f} " for v in row))
    pairs = [v for row in matrix for v in row if v is not None]
    gpu_to_gpu = sum(pairs) / len(pairs)
    print(f"\ngpu -> gpu, average of {len(pairs)} pairs: {gpu_to_gpu:.1f} GB/s, "
          f"{gpu_to_gpu / gpu_to_host:.0f}x the speed of gpu -> host")
else:
    gpu_to_gpu = None
    print("\nOne GPU: no links between GPUs to measure.")

save_result("01-cluster", "02_link_bandwidth", {
    "buffer_mb": BUFFER_BYTES // 2**20, "host_to_gpu": host_to_gpu, "gpu_to_host": gpu_to_host,
    "gpu_to_gpu": gpu_to_gpu, "matrix": matrix,
})
