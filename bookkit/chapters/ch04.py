"""Chapter 4, data parallelism: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

import math

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "04-data-parallelism"
GB = 2**30
COUNTS = (1, 2, 4, 8)
KINDS = (("fp32", "32-bit"), ("mixed", "mixed precision"))
DIR = "code/04-data-parallelism"


def runs(result) -> dict:
    return {g: result("a100", CH, f"02_train_step_g{g}") for g in COUNTS}


def speedup(rs: dict, kind: str, g: int) -> float:
    return rs[g][kind]["tokens_per_s"] / rs[1][kind]["tokens_per_s"]


# ---------------------------------------------------------------- figures

TINY = [(1, 3), (3, 5), (5, 7), (7, 9)]  # the gradient of each example, two examples per GPU


def tiny_example() -> Fig:
    """Eight examples on four GPUs: the average of the averages is the average."""
    f = Fig(720, 276, "Averaging four local gradients gives the gradient of the whole batch")
    cols = [250 + i * 132 for i in range(4)]
    means = [sum(pair) // 2 for pair in TINY]
    total = sum(means) // len(means)
    for y, text in ((60, "gradient of each example"), (118, "average on each GPU"),
                    (218, "what every GPU holds")):
        f.text(16, y, text, "f-lbl small")
    f.text(16, 168, "all-reduce", "f-lbl small")
    f.rect(cols[0] - 46, 152, cols[-1] - cols[0] + 92, 24, "f-cell hot")
    f.text((cols[0] + cols[-1]) / 2, 169, "add the four, divide by 4", "f-lbl small", "middle")
    for i, cx in enumerate(cols):
        f.tag(cx, 6, f"GPU {i}", "middle")
        for k, value in enumerate(TINY[i]):
            f.rect(cx - 36 + k * 36, 40, 36, 30, "f-cell cached")
            f.text(cx - 18 + k * 36, 60, value, "f-mono", "middle")
        f.wire([(cx, 70), (cx, 97)])
        f.rect(cx - 36, 98, 72, 30, "f-box")
        f.text(cx, 118, means[i], "f-mono", "middle")
        f.wire([(cx, 128), (cx, 151)])
        f.wire([(cx, 176), (cx, 197)])
        f.rect(cx - 36, 198, 72, 30, "f-box")
        f.text(cx, 218, total, "f-mono", "middle")
    every = " + ".join(str(v) for pair in TINY for v in pair)
    f.text(16, 260, f"One GPU with all eight examples: ({every}) / 8 = {total}. The same number.",
           "f-lbl small mute")
    return f


def speedup_chart(rs: dict) -> Fig:
    """Speed-up against the number of GPUs, with the ideal line for comparison."""
    f = Fig(600, 340, "Speed-up of data parallelism against the number of GPUs")
    x0, x1, y0, y1, top = 66, 560, 284, 34, COUNTS[-1]
    px = lambda g: x0 + (x1 - x0) * g / top  # noqa: E731
    py = lambda s: y0 - (y0 - y1) * s / top  # noqa: E731
    for s in range(0, top + 1, 2):
        f.line(x0, py(s), x1, py(s), "f-rule")
        f.text(x0 - 8, py(s) + 4, s, "f-tick", "end")
    f.line(x0, y0, x1, y0, "f-axis")
    for g in COUNTS:
        f.text(px(g), y0 + 18, g, "f-tick", "middle")
    f.text(x0 - 46, 16, "times the throughput of one GPU", "f-tick")
    f.text((x0 + x1) / 2, 330, "GPUs", "f-tick", "middle")
    f.o.append(f'<line x1="{px(0):g}" y1="{py(0):g}" x2="{px(top):g}" y2="{py(top):g}" '
               'class="f-chip ghost"/>')
    for kind, cls in (("fp32", "a"), ("mixed", "b")):
        pts = [(px(g), py(speedup(rs, kind, g))) for g in COUNTS]
        f.o.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                   + f'" class="f-series {cls}"/>')
        for x, y in pts:
            f.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f-dot {cls}"/>')
    # The legend sits top left, where no line can reach, on a white card over the grid.
    f.rect(76, 40, 286, 64, "f-cell")
    rows = [("ghost", f"ideal: {top} GPUs, {top} times the work"),
            ("a", f"32-bit: {speedup(rs, 'fp32', top):.1f} at {top} GPUs"),
            ("b", f"mixed precision: {speedup(rs, 'mixed', top):.1f} at {top} GPUs")]
    for i, (cls, text) in enumerate(rows):
        y = 54 + i * 20
        if cls == "ghost":
            f.o.append(f'<line x1="84" y1="{y}" x2="112" y2="{y}" class="f-chip ghost"/>')
        else:
            f.o.append(f'<line x1="84" y1="{y}" x2="112" y2="{y}" class="f-series {cls}"/>')
        f.text(120, y + 4, text, "f-tick strong")
    return f


def share_bars(rs: dict) -> Fig:
    """Where the time of one step goes, for every GPU count, in both number formats."""
    f = Fig(720, 356, "The share of a training step spent in the all-reduce")
    x0, w, row = 96, 340, 30
    parts = (("compute", "f-cell"), ("all_reduce", "f-cell hot"), ("update", "f-cell mask"))
    y = 14
    for kind, title in KINDS:
        f.tag(16, y, title)
        y += 30
        for g in COUNTS:
            r = rs[g][kind]
            f.text(16, y + 15, f"{g} GPU{'s' if g > 1 else ''}", "f-lbl small")
            x = x0
            for key, cls in parts:
                seg = w * r[key] / r["step"]
                f.rect(x, y, seg, 20, cls)
                x += seg
            f.o.append(f'<rect x="{x0}" y="{y}" width="{w}" height="20" fill="none" '
                       'stroke="var(--ink)" stroke-width="1.4"/>')
            f.text(x0 + w + 12, y + 15, f"{r['step']:,.0f} ms, {r['all_reduce'] / r['step']:.0%} in the all-reduce",
                   "f-tick strong")
            y += row
        y += 12
    f.swatch(x0, y + 8, "f-cell", "forward and backward")
    f.swatch(x0 + 190, y + 8, "f-cell hot", "all-reduce")
    f.swatch(x0 + 300, y + 8, "f-cell mask", "optimizer")
    return f


def timeline() -> Fig:
    """A schematic of one step on a three-layer model, waiting against overlapping."""
    f = Fig(720, 330, "Sending each gradient as soon as it is ready shortens the step")
    x0, fw, bw, aw, uw, h = 160, 92, 70, 50, 60, 26

    def lanes(y, title, sends, update_at):
        f.tag(16, y, title)
        f.text(16, y + 50, "the GPU computes", "f-lbl small")
        f.text(16, y + 90, "the network carries", "f-lbl small")
        f.line(x0, y + 32, x0, y + 100, "f-axis")
        f.rect(x0, y + 32, fw, h, "f-box")
        f.text(x0 + fw / 2, y + 50, "forward", "f-lbl small", "middle")
        for k, layer in enumerate((3, 2, 1)):
            x = x0 + fw + k * bw
            f.rect(x, y + 32, bw, h, "f-box soft")
            f.text(x + bw / 2, y + 50, f"layer {layer}", "f-lbl small", "middle")
        for layer, x in zip((3, 2, 1), sends, strict=True):
            f.rect(x, y + 72, aw, h, "f-cell hot")
            f.o.append(f'<rect x="{x}" y="{y + 72}" width="{aw}" height="{h}" fill="none" '
                       'stroke="var(--ink)" stroke-width="1.4"/>')
            f.text(x + aw / 2, y + 90, f"g {layer}", "f-mono", "middle")
        f.rect(update_at, y + 32, uw, h, "f-box dark")
        f.text(update_at + uw / 2, y + 50, "update", "f-lbl small inv", "middle")
        return update_at + uw

    back_end = x0 + fw + 3 * bw
    f.text(x0 + fw + 1.5 * bw, 36, "backward pass, last layer first", "f-lbl small mute", "middle")
    end_a = lanes(40, "wait for the end", [back_end + k * aw for k in range(3)],
                  back_end + 3 * aw)
    end_b = lanes(180, "send when ready", [x0 + fw + (k + 1) * bw for k in range(3)],
                  back_end + aw)
    f.o.append(f'<line x1="{end_a}" y1="52" x2="{end_a}" y2="296" class="f-chip ghost"/>')
    f.o.append(f'<line x1="{end_b}" y1="192" x2="{end_b}" y2="296" class="f-chip ghost"/>')
    f.wire([(end_a - 2, 290), (end_b + 2, 290)])
    f.text((end_a + end_b) / 2, 312, "time saved", "f-lbl small", "middle")
    f.text(16, 312, "A sketch, not a measurement.", "f-lbl small mute")
    return f


def memory_rooms(rs: dict) -> Fig:
    """Every GPU of every run, drawn as an 80 GB box filled to its measured peak."""
    f = Fig(720, 222, "Memory in use on every GPU, for 1, 2, 4 and 8 GPUs")
    x0, cell, gap, h, row = 96, 62, 8, 22, 34
    total = 80  # GB on one of these GPUs
    state = rs[1]["gradient_bytes"] * 4 / GB
    for k, g in enumerate(COUNTS):
        y = 14 + k * row
        peak = rs[g]["fp32"]["peak_gb"]
        f.text(16, y + 16, f"{g} GPU{'s' if g > 1 else ''}", "f-lbl small")
        for i in range(g):
            x = x0 + i * (cell + gap)
            f.rect(x, y, cell * state / total, h, "f-cell mask")
            f.rect(x + cell * state / total, y, cell * (peak - state) / total, h, "f-cell cached")
            f.o.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{h}" fill="none" '
                       'stroke="var(--ink)" stroke-width="1.4"/>')
        if g < COUNTS[-1]:
            f.text(x0 + g * (cell + gap) + 6, y + 16, f"{peak:.1f} GB at the peak, on each",
                   "f-tick strong")
    y = 14 + len(COUNTS) * row + 22
    f.swatch(x0, y, "f-cell mask", f"16 bytes per parameter: {state:.1f} GB")
    f.swatch(x0 + 250, y, "f-cell cached", "the rest of the peak, mostly activations")
    f.swatch(x0 + 250, y + 24, "f-cell", f"free, out of {total} GB")
    return f


# ---------------------------------------------------------------- the animation

CAPTIONS = [
    "One batch of 8 sequences arrives. Every GPU holds the same weights.",
    "The batch is cut into 4 slices of 2 sequences, one slice for each GPU.",
    "Forward: each GPU runs its own slice through its own copy of the model.",
    "Backward: each GPU now has a gradient. The four differ, because the data differed.",
    "All-reduce: the four gradients cross the network and are added up.",
    "Every GPU receives the same average gradient.",
    "Each optimizer applies the same gradient to the same weights. The copies still match.",
]
LOSSES = ("2.9", "3.4", "3.1", "3.6")


def step_frame(step: int) -> Fig:
    """One data-parallel training step on four GPUs. Only what `step` changes moves."""
    f = Fig(720, 392, "One training step of data parallelism on four GPUs")
    cols = [104 + i * 170 for i in range(4)]
    means = [sum(pair) // 2 for pair in TINY]
    average = sum(means) // len(means)
    # The batch, top: eight sequences in a row, present until it has been handed out.
    f.text(30, 14, "the batch: 8 sequences", "f-lbl small")
    for cx in cols:
        for k in range(2):
            f.rect(cx - 30 + k * 30, 22, 28, 24, "f-cell cached" if step == 0 else "f-chip ghost")
    for i, cx in enumerate(cols):
        f.wire([(cx, 48), (cx, 69)])
        f.rect(cx - 74, 70, 148, 220, "f-box soft")
        f.text(cx, 90, f"GPU {i}", "f-lbl", "middle")
        # the slice of the batch this GPU works on
        for k in range(2):
            f.rect(cx - 30 + k * 30, 100, 28, 26, "f-cell cached" if step >= 1 else "f-chip ghost")
        # the model copy
        f.rect(cx - 62, 138, 124, 48, "f-box")
        f.text(cx, 158, "model copy", "f-lbl small", "middle")
        f.text(cx, 176, "weights v2" if step >= 6 else "weights v1", "f-mono", "middle")
        # what the forward pass produced
        f.text(cx, 206, f"loss {LOSSES[i]}" if 2 <= step <= 5 else "", "f-lbl small mute", "middle")
        # the gradient
        if step < 3 or step >= 6:
            f.rect(cx - 62, 218, 124, 46, "f-chip ghost")
            f.text(cx, 245, "no gradient", "f-lbl small mute", "middle")
        else:
            f.rect(cx - 62, 218, 124, 46, "f-cell hot" if step == 4 else "f-chip")
            f.text(cx, 237, "gradient", "f-lbl small", "middle")
            f.text(cx, 255, average if step == 5 else means[i], "f-mono", "middle")
        if step == 4:
            f.wire([(cx, 290), (cx, 317)])  # gradients go down into the network
        if step == 5:
            f.wire([(cx, 318), (cx, 291)])  # and the average comes back up
    # the network, bottom: lit only while gradients are crossing it
    busy = step in (4, 5)
    f.rect(cols[0] - 74, 318, cols[-1] - cols[0] + 148, 28, "f-cell hot" if busy else "f-box")
    label = ("all-reduce: add the four gradients" if step == 4 else
             f"all-reduce: ({' + '.join(map(str, means))}) / 4 = {average}, to everyone"
             if step == 5 else "the links between the GPUs: idle")
    f.text((cols[0] + cols[-1]) / 2, 337, label, "f-lbl small", "middle")
    note = ("The same weights on every GPU, before and after." if step in (0, 6) else
            "No GPU has seen another GPU's data." if step in (1, 2, 3) else
            "This is the only moment the GPUs talk to each other.")
    f.text(16, 376, note, "f-lbl small mute")
    return f


def lr_runs(result) -> list:
    """The one-GPU run, then the three eight-GPU runs, in the order the script made them."""
    one = result("a100", CH, "05_learning_rate_g1")["runs"]
    many = result("a100", CH, "05_learning_rate_g8")["runs"]
    return [*one.values(), *many.values()]


def figures(result) -> dict:
    rs = runs(result)
    overlap = result("a100", CH, "03_overlap")
    batch = result("a100", CH, "04_batch_size")
    steps = [r["step"] for r in overlap["rows"].values()]
    return {
        "c04_tiny": tiny_example(),
        "c04_step_flow": flow("One data-parallel training step", [
            ("Forward and backward", "on this GPU's slice only"),
            ("Wait for the others", "every GPU has its gradient"),
            ("All-reduce the gradients", "add over GPUs, divide by G"),
            ("Optimizer step", "the same update everywhere")], loop=(1, 4)),
        "c04_speedup": speedup_chart(rs),
        "c04_share": share_bars(rs),
        "c04_timeline": timeline(),
        "c04_overlap": charts.bar_chart(
            "Time of one step for six ways of synchronising the gradients",
            ["no sharing", "at the end", "per tensor", "per layer", "DDP", "DDP, views"], steps,
            "milliseconds for one step", "how the gradients are synchronised"),
        "c04_batch": charts.line_chart(
            "Throughput against the batch on each GPU",
            [str(r["batch"]) for r in batch["rows"]],
            [("throughput", [r["tokens_per_s"] / 1000 for r in batch["rows"]], "a")],
            "thousand tokens per second", "sequences on each GPU", unit="thousand",
            fmt="{:.0f}", end_labels=False),
        "c04_memory": memory_rooms(rs),
        "c04_lr": charts.bar_chart(
            "Loss before training and after the same number of tokens in four runs",
            ["untrained", "1 GPU", "8, same rate", "8, rate * 8", "8, warm-up"],
            [math.log(512), *[r["loss"] for r in lr_runs(result)]],
            "loss on unseen data, lower is better",
            "every run sees the same number of tokens", fmt="{:.2f}"),
    }


def animations(result) -> dict:
    return {"c04_step": [(step_frame(i), caption) for i, caption in enumerate(CAPTIONS)]}


PANELS = {
    "c04_step": ("c04_step_flow", f"{DIR}/02_train_step.py", "train_step",
                 {1: ["logits = model(ids)", "loss = F.cross_entropy", "loss.backward()",
                      "with torch.autocast"],
                  2: ["dist.barrier()"],
                  3: ["dist.all_reduce", "for p in model.parameters()", "if G > 1"],
                  4: ["optimizer.step()", "optimizer.zero_grad"]},
                 "code-wide"),
}

LISTINGS = {
    "c04_slice": (f"{DIR}/01_same_gradient.py", ("# 2. The batch is split", "my_targets = targets.chunk")),
    "c04_average": (f"{DIR}/01_same_gradient.py",
                    ("# 4. The one step", "dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)")),
    "c04_tensor": (f"{DIR}/03_overlap.py", ("# Way 2.", "in_flight.clear()")),
    "c04_layer": (f"{DIR}/03_overlap.py", ("# Way 3.", "buckets.clear()")),
}


def _torchrun(n: int, script: str) -> str:
    return f"uv run torchrun --nproc_per_node={n} {DIR}/{script}.py"


OUTPUTS = {
    "c04_same": ("a100", CH, "01_same_gradient", None, _torchrun(8, "01_same_gradient")),
    "c04_g1": ("a100", CH, "02_train_step_g1", None, _torchrun(1, "02_train_step")),
    "c04_g8": ("a100", CH, "02_train_step_g8", None, _torchrun(8, "02_train_step")),
    "c04_overlap": ("a100", CH, "03_overlap", None, _torchrun(8, "03_overlap")),
    "c04_batch": ("a100", CH, "04_batch_size", None, _torchrun(8, "04_batch_size")),
    "c04_spark": ("spark", CH, "01_same_gradient", None, _torchrun(8, "01_same_gradient")),
    "c04_lr_g1": ("a100", CH, "05_learning_rate_g1", None, _torchrun(1, "05_learning_rate")),
    "c04_lr_g8": ("a100", CH, "05_learning_rate_g8", None, _torchrun(8, "05_learning_rate")),
}


def variables(result) -> dict:
    rs = runs(result)
    same = result("a100", CH, "01_same_gradient")
    overlap = result("a100", CH, "03_overlap")
    batch = result("a100", CH, "04_batch_size")["rows"]
    link = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]  # GB per second
    rate = result("a100", "01-cluster", "03_compute_rate")
    top = COUNTS[-1]
    grad_gb = rs[top]["gradient_bytes"] / GB
    v: dict = {
        "gpus": top, "batch": rs[top]["batch"], "tokens": f"{rs[top]['tokens']:,}",
        "tokens_per_gpu": f"{rs[top]['batch'] * rs[top]['tokens']:,}",
        "grad_gb": f"{grad_gb:.1f}",
        "same": {
            "gpus": same["gpus"], "batch": same["batch"], "tokens": same["tokens"],
            "sequences": same["gpus"] * same["batch"],
            "largest": f"{same['largest']:.2f}",
            "difference": f"{same['gap']:.7f}",
            "one_in": f"{float(format(1 / same['relative'], '.1g')):,.0f}",
        },
    }
    for kind, _ in KINDS:
        for g in COUNTS:
            r = rs[g][kind]
            v[f"{kind}_g{g}"] = {
                "step": f"{r['step']:,.0f}", "compute": f"{r['compute']:,.0f}",
                "all_reduce": f"{r['all_reduce']:.0f}", "update": f"{r['update']:.0f}",
                "tokens_per_s": f"{r['tokens_per_s']:,.0f}",
                "share": f"{r['all_reduce'] / r['step'] * 100:.0f}",
                "speedup": f"{speedup(rs, kind, g):.1f}",
                "efficiency": f"{speedup(rs, kind, g) / g * 100:.0f}",
                "peak": f"{r['peak_gb']:.1f}",
            }
    one, many = rs[1], rs[top]
    # Chapter 1's link speed, applied to a ring all-reduce of the gradients.
    sent_gb = 2 * (top - 1) / top * grad_gb
    predicted_ms = sent_gb / link * 1000
    measured_ms = many["mixed"]["all_reduce"]
    v["ring"] = {
        "ratio": f"{measured_ms / predicted_ms:.1f}",
        "effective_gb_s": f"{sent_gb / (measured_ms / 1000):.0f}",
        "tflop": f"{measured_ms / 1000 * rate['bf16_tflops']:.0f}",
        "tflop_fp32": f"{measured_ms / 1000 * rate['fp32_tflops']:.0f}",
    }
    for g in COUNTS[1:]:
        sent = 2 * (g - 1) / g * grad_gb
        v["ring"][f"g{g}"] = {"sent_gb": f"{sent:.1f}", "predicted_ms": f"{sent / link * 1000:.0f}",
                              "measured_ms": f"{rs[g]['mixed']['all_reduce']:.0f}"}
    v["mixed_gain_g1"] = f"{one['fp32']['step'] / one['mixed']['step']:.1f}"
    v["mixed_gain_top"] = f"{many['fp32']['step'] / many['mixed']['step']:.1f}"
    v["compute_stretch_fp32"] = f"{(many['fp32']['compute'] / one['fp32']['compute'] - 1) * 100:.0f}"
    v["compute_stretch_mixed"] = f"{(many['mixed']['compute'] / one['mixed']['compute'] - 1) * 100:.0f}"
    for g in (1, top):  # how long 10 billion tokens take at the measured rate
        v[f"days_g{g}"] = f"{1e10 / rs[g]['mixed']['tokens_per_s'] / 86400:.1f}"
        v[f"rate_g{g}"] = f"{float(format(rs[g]['mixed']['tokens_per_s'], '.2g')):,.0f}"
    # model.py: seven weight matrices and two norm scales in each layer, the embedding, the last norm
    v["tensors"] = {"large": 22 * 7 + 1, "all": 22 * 9 + 2}
    v["state_gb"] = f"{rs[top]['gradient_bytes'] * 4 / GB:.1f}"
    keys = ("none", "end", "tensor", "layer", "ddp", "ddp_view")
    rows = dict(zip(keys, overlap["rows"].values(), strict=True))
    end = rows["end"]["step"]
    v["overlap"] = {k: {"step": f"{r['step']:.0f}", "added": f"{r['step'] - rows['none']['step']:.0f}",
                        "saved": f"{(end - r['step']) / end * 100:.0f}",
                        "hidden": f"{(end - r['step']) / (end - rows['none']['step']) * 100:.0f}"}
                    for k, r in rows.items()}
    valid = [(r["step"], name) for name, r in overlap["rows"].items() if r["identical"]]
    v["overlap"]["best"] = min(valid)[1]
    v["bsz"] = {f"b{r['batch']}": {
        "step": f"{r['step']:.0f}", "all_reduce": f"{r['all_reduce']:.0f}",
        "share": f"{r['share'] * 100:.0f}", "tokens_per_s": f"{r['tokens_per_s']:,.0f}",
        "peak": f"{r['peak_gb']:.1f}", "peak_backward": f"{r['peak_backward_gb']:.1f}",
        "peak_update": f"{r['peak_update_gb']:.1f}"} for r in batch}
    # The batches whose highest point is set by the optimizer step, not by the activations.
    flat = [str(r["batch"]) for r in batch if r["peak_update_gb"] >= r["peak_backward_gb"]]
    v["bsz"]["optimizer_bound"] = " and ".join(flat)
    v["bsz"]["update_low"] = f"{min(r['peak_update_gb'] for r in batch):.1f}"
    v["bsz"]["update_high"] = f"{max(r['peak_update_gb'] for r in batch):.1f}"
    v["bsz"]["gain"] = f"{batch[-1]['tokens_per_s'] / batch[0]['tokens_per_s']:.1f}"
    v["bsz"]["largest"] = batch[-1]["batch"]
    v["bsz"]["smallest"] = batch[0]["batch"]
    one, same_rate, scaled, warm = lr_runs(result)
    lr = result("a100", CH, "05_learning_rate_g8")
    v["lr"] = {
        "base": f"{one['lr']:g}", "scaled": f"{scaled['lr']:g}", "tokens": f"{lr['tokens']:,}",
        "batch": lr["batch"], "big_batch": lr["batch"] * lr["gpus"],
        "steps_g1": one["steps"], "steps_g8": scaled["steps"],
        "start": f"{math.log(512):.1f}", "loss_g1": f"{one['loss']:.2f}",
        "loss_same": f"{same_rate['loss']:.2f}", "loss_scaled": f"{scaled['loss']:.2f}",
        "loss_warm": f"{warm['loss']:.2f}",
    }
    return {"c04": v}
