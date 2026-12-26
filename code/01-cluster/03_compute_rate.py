"""How fast does one GPU compute? Time a large matrix multiplication in two number formats.

The answer is in TFLOP/s: trillions of floating-point operations per second. Multiplying two
N x N matrices takes 2 * N * N * N operations.
"""

import torch

from dts import save_result, timer

N, WARMUP, REPEATS = 8192, 3, 20
FLOPS = 2 * N * N * N  # one multiply and one add for each of N * N * N terms


def tflops(dtype) -> float:
    a = torch.randn(N, N, device="cuda", dtype=dtype)
    b = torch.randn(N, N, device="cuda", dtype=dtype)
    for _ in range(WARMUP):
        a @ b
    with timer() as t:
        for _ in range(REPEATS):
            a @ b
    return FLOPS * REPEATS / (t.ms / 1000) / 1e12


fp32 = tflops(torch.float32)
bf16 = tflops(torch.bfloat16)
print(f"matrix multiply, {N} x {N}")
print(f"  fp32 (32-bit numbers): {fp32:6.1f} TFLOP/s")
print(f"  bf16 (16-bit numbers): {bf16:6.1f} TFLOP/s   {bf16 / fp32:.1f}x faster")

save_result("01-cluster", "03_compute_rate", {"n": N, "fp32_tflops": fp32, "bf16_tflops": bf16})
