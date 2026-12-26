"""What is in this machine, and how are its GPUs wired to each other?

Prints every GPU and the kind of link between each pair, read from the driver.
"""

import subprocess

import torch

from dts import GB, gpu_count, save_result

n = gpu_count()
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {n} GPU(s)")
gpus = []
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    gpus.append({"index": i, "name": props.name, "memory_gb": round(props.total_memory / GB, 1)})
    print(f"  gpu {i}: {props.name}, {props.total_memory / GB:.0f} GB")

# NCCL is the library that moves tensors between GPUs. bf16 is the 16-bit format training uses.
nccl = torch.distributed.is_nccl_available()
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(f"NCCL available: {nccl}   bf16 supported: {bf16}")

# `nvidia-smi topo -m` prints a table: row and column are devices, the cell is their link.
links = []
if n > 1:
    table = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    rows = [line.split() for line in table.splitlines() if line.startswith("GPU")]
    links = [row[1:1 + n] for row in rows[:n]]  # keep the GPU-to-GPU corner of the table
    print("\nlink between each pair of GPUs (X is the GPU itself):")
    print("      " + " ".join(f"gpu{j:<3}" for j in range(n)))
    for i, row in enumerate(links):
        print(f"gpu{i}  " + " ".join(f"{cell:<6}" for cell in row))
else:
    print("\nOne GPU: there are no links between GPUs to list.")

kinds = sorted({cell for row in links for cell in row if cell != "X"})
save_result("01-cluster", "01_inventory",
            {"gpus": gpus, "nccl": nccl, "bf16": bf16, "links": links, "link_kinds": kinds})
