"""How much memory does training need, before a single token is processed?

Pure arithmetic: count the parameters from the shape, then multiply by the bytes each one
costs during training. Runs anywhere, with no GPU.
"""

from dts import GB, save_result
from llama_shape import Config, count_parameters, training_bytes

CARD_GB = 80  # one large data-centre GPU

cfg = Config()
P = count_parameters(cfg)
print(f"our model: V={cfg.vocab} D={cfg.width} L={cfg.layers} F={cfg.mlp}")
print(f"parameters, from the shape: {P:,}  ({P / 1e9:.2f} billion)\n")

parts = {"weights": 4, "gradients": 4, "optimizer (Adam)": 8}
print(f"{'held in memory':<18} {'bytes each':>10} {'total':>10}")
for name, each in parts.items():
    print(f"{name:<18} {each:>10} {P * each / GB:>7.1f} GB")
total = training_bytes(P)
print(f"{'together':<18} {sum(parts.values()):>10} {total / GB:>7.1f} GB\n")

# The same multiplication for published model sizes (nominal parameter counts).
MODELS = {"this chapter's model": P, "8B": 8e9, "70B": 70e9, "405B": 405e9}
rows = []
print(f"{'model':<22} {'weights only':>13} {'to train':>10} {'80 GB GPUs':>11}")
for name, params in MODELS.items():
    weights, train = params * 4 / GB, training_bytes(int(params)) / GB
    cards = train / CARD_GB
    print(f"{name:<22} {weights:>10.0f} GB {train:>7.0f} GB {cards:>11.1f}")
    rows.append({"model": name, "parameters": params, "weights_gb": weights, "train_gb": train,
                 "cards": cards})

print("\nTraining needs four times the memory of the weights, and that is before activations.")
save_result("02-memory-wall", "01_bytes_per_parameter", {
    "config": cfg.__dict__, "parameters": P, "bytes_per_parameter": 16, "train_bytes": total,
    "card_gb": CARD_GB, "models": rows,
})
