"""Watch memory rise and fall through real training steps, and compare it with the arithmetic.

After each phase of a step the script records two numbers from the GPU: what is held right
now, and the highest point reached during that phase.

    uv run python code/02-memory-wall/02_measure_step.py
    uv run python code/02-memory-wall/02_measure_step.py --layers 8     # for a smaller GPU
"""

import argparse

import torch
import torch.nn.functional as F

from dts import GB, save_result
from llama_shape import Config, LlamaShape, count_parameters

parser = argparse.ArgumentParser()
parser.add_argument("--layers", type=int, default=Config.layers)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--tokens", type=int, default=1024)
parser.add_argument("--steps", type=int, default=3)
args = parser.parse_args()

cfg = Config(layers=args.layers)
P = count_parameters(cfg)
rows = []


def record(step: int, phase: str) -> None:
    """Note what the GPU holds now and the peak since the last note, then reset the peak."""
    torch.cuda.synchronize()
    held, peak = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
    rows.append({"step": step, "phase": phase, "held": held, "peak": peak})
    print(f"{step:>4}  {phase:<20} {held / GB:>8.2f} GB {peak / GB:>8.2f} GB")
    torch.cuda.reset_peak_memory_stats()


torch.manual_seed(0)
print(f"model: {P / 1e9:.2f} billion parameters, batch {args.batch} x {args.tokens} tokens\n")
print(f"{'step':>4}  {'after':<20} {'held':>11} {'peak':>11}")

model = LlamaShape(cfg).cuda()
assert sum(p.numel() for p in model.parameters()) == P  # the formula matches the real model
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
record(0, "loading the weights")

for step in range(1, args.steps + 1):
    ids = torch.randint(0, cfg.vocab, (args.batch, args.tokens), device="cuda")
    targets = torch.randint(0, cfg.vocab, (args.batch, args.tokens), device="cuda")

    logits = model(ids)  # forward: every layer keeps its output for the backward pass
    loss = F.cross_entropy(logits.view(-1, cfg.vocab), targets.view(-1))
    record(step, "forward")

    loss.backward()  # backward: one gradient per weight; activations are released
    del logits, loss
    record(step, "backward")

    optimizer.step()  # Adam creates its two averages per weight on the first step
    record(step, "optimizer step")

    optimizer.zero_grad(set_to_none=True)  # gradients are dropped until the next step
    record(step, "clearing gradients")

held = {(r["step"], r["phase"]): r["held"] for r in rows}
weights = held[(0, "loading the weights")]
gradients = held[(1, "backward")] - weights
adam = held[(1, "clearing gradients")] - weights
activations = held[(2, "forward")] - (weights + adam)  # what a forward pass adds
top = max(rows, key=lambda r: r["peak"])  # the phase in which memory was highest
peak = top["peak"]

print(f"\n{'':<14} {'measured':>10} {'arithmetic':>12}")
checks = (("weights", weights, 4), ("gradients", gradients, 4), ("optimizer", adam, 8))
for name, got, each in checks:
    print(f"{name:<14} {got / GB:>7.2f} GB {P * each / GB:>9.2f} GB")
print(f"{'activations':<14} {activations / GB:>7.2f} GB {'depends on the batch':>12}")
print(f"{'highest point':<14} {peak / GB:>7.2f} GB   "
      f"reached during: {top['phase']}, step {top['step']}")

save_result("02-memory-wall", "02_measure_step", {
    "parameters": P, "layers": cfg.layers, "batch": args.batch, "tokens": args.tokens,
    "weights": weights, "gradients": gradients, "optimizer": adam, "activations": activations,
    "peak": peak, "peak_phase": top["phase"], "rows": rows,
})
