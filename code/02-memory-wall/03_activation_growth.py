"""The one part of training memory that settings can change: activations.

Measure the memory a forward pass adds as the sequence gets longer, with 32-bit numbers
and again with 16-bit numbers (mixed precision).
"""

import argparse

import torch
import torch.nn.functional as F

from dts import GB, save_result
from llama_shape import Config, LlamaShape, count_parameters

parser = argparse.ArgumentParser()
parser.add_argument("--layers", type=int, default=Config.layers)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--tokens", type=int, nargs="+", default=[256, 512, 1024, 2048])
args = parser.parse_args()

cfg = Config(layers=args.layers)
torch.manual_seed(0)
model = LlamaShape(cfg).cuda()
weights = torch.cuda.memory_allocated()


def forward_adds(tokens: int, mixed: bool) -> int:
    """Bytes a forward pass holds on top of the weights, at its highest point."""
    ids = torch.randint(0, cfg.vocab, (args.batch, tokens), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab).float(), ids.view(-1))
    torch.cuda.synchronize()
    added = torch.cuda.max_memory_allocated() - weights
    loss.backward()  # release the activations the usual way
    model.zero_grad(set_to_none=True)
    del logits, loss
    return added


rows = []
print(f"model: {count_parameters(cfg) / 1e9:.2f} billion parameters, batch {args.batch}")
print(f"weights: {weights / GB:.2f} GB in both cases\n")
print(f"{'tokens':>7} {'32-bit':>10} {'16-bit':>10} {'difference':>11}")
for tokens in args.tokens:
    full, mixed = forward_adds(tokens, False), forward_adds(tokens, True)
    print(f"{tokens:>7} {full / GB:>7.2f} GB {mixed / GB:>7.2f} GB {(mixed - full) / GB:>+8.2f} GB")
    rows.append({"tokens": tokens, "fp32": full, "bf16": mixed})

print("\nWhat a forward pass adds grows with the sequence. The weights did not change at all.")
save_result("02-memory-wall", "03_activation_growth",
            {"batch": args.batch, "weights": weights, "rows": rows})
