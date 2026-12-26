"""Chapter 5, ZeRO and FSDP: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "05-zero-and-fsdp"
GB = 2**30
D = "code/05-zero-and-fsdp"
SHORT = ["data parallel", "stage 1", "stage 2", "stage 3"]


def _formula(stage: int, gpus: int) -> tuple[float, float, float]:
    """Bytes per parameter on one GPU: (weights, gradients, optimizer state)."""
    return (4 / gpus if stage >= 3 else 4, 4 / gpus if stage >= 2 else 4,
            8 / gpus if stage >= 1 else 8)


def waste() -> Fig:
    """Data parallelism: four GPUs, four identical copies of the state, four different batches."""
    f = Fig(720, 300, "Under data parallelism every GPU holds the same sixteen bytes per parameter")
    parts = [("weights", 4, "4 bytes"), ("gradients", 4, "4 bytes"), ("optimizer state", 8, "8 bytes")]
    for i in range(4):
        x = 24 + i * 174
        f.rect(x, 14, 150, 26, "f-box dark")
        f.text(x + 75, 32, f"GPU {i}", "f-lbl inv", "middle")
        y = 50
        for name, size, sub in parts:
            h = size * 11
            f.rect(x, y, 150, h, "f-box" if i == 0 else "f-cell waste")
            if i:
                f.o.append(f'<rect x="{x}" y="{y}" width="150" height="{h}" fill="none" stroke="var(--ink)" stroke-width="1.4"/>')
            f.text(x + 75, y + h / 2 - 2, name, "f-lbl small", "middle")
            f.text(x + 75, y + h / 2 + 14, sub, "f-lbl small mute", "middle")
            y += h
        f.rect(x, y + 12, 150, 30, "f-cell cached")
        f.o.append(f'<rect x="{x}" y="{y + 12}" width="150" height="30" fill="none" stroke="var(--ink)" stroke-width="1.4"/>')
        f.text(x + 75, y + 32, f"activations of batch {i}", "f-lbl small", "middle")
    f.swatch(24, 290, "f-cell waste", "a copy of what GPU 0 already holds")
    f.swatch(330, 290, "f-cell cached", "different on every GPU, so not a copy")
    return f


def stages(gpus: int = 8) -> Fig:
    """What one of eight GPUs holds under each stage, to scale. The shares are marigold."""
    f = Fig(720, 268, f"Bytes per parameter held by one of {gpus} GPUs under each ZeRO stage")
    x0, unit, bar = 150, 30, 30
    names = ["data parallelism", "ZeRO stage 1", "ZeRO stage 2", "ZeRO stage 3"]
    for k, (label, at) in enumerate((("weights", 0), ("gradients", 4), ("optimizer state", 8))):
        width = (4 if k < 2 else 8) * unit
        f.o.append(f'<path d="M{x0 + at * unit + 2:g},34 V26 H{x0 + at * unit + width - 2:g} V34" class="f-wire"/>')
        f.text(x0 + at * unit + width / 2, 18, label, "f-lbl small", "middle")
    for stage, name in enumerate(names):
        y = 46 + stage * 50
        f.text(x0 - 12, y + 20, name, "f-lbl small", "end")
        at, total = 0.0, 0.0
        for full, held in zip((4, 4, 8), _formula(stage, gpus), strict=True):
            x = x0 + at * unit
            if held < full:
                f.rect(x, y, full * unit, bar, "f-chip ghost")
                f.rect(x, y, held * unit, bar, "f-chip hot")
            else:
                f.rect(x, y, full * unit, bar, "f-chip")
            at += full
            total += held
        f.text(x0 + 16 * unit + 12, y + 20, f"{total:g} bytes", "f-tick strong")
    f.swatch(x0, 258, "f-chip hot", f"a 1/{gpus} share, kept")
    f.rect(x0 + 190, 247, 14, 14, "f-chip ghost")
    f.text(x0 + 212, 259, "held by the other GPUs", "f-lbl small")
    return f


def collectives() -> Fig:
    """All-reduce, reduce-scatter and all-gather on four GPUs and a vector of four numbers."""
    f = Fig(720, 246, "What each of the three collectives leaves on every GPU")
    cell = 17
    panels = [("all-reduce", "full", "sum"), ("reduce-scatter", "full", "share"),
              ("all-gather", "piece", "all")]

    def block(x, y, kind, names):
        for r in range(4):
            if names:
                f.text(x - 6, y + r * 26 + 13, f"GPU {r}", "f-tick", "end")
            for c in range(4):
                cls = {"full": "f-chip", "sum": "f-chip hot",
                       "share": "f-chip hot" if c == r else "f-chip ghost",
                       "piece": "f-chip" if c == r else "f-chip ghost",
                       "all": "f-chip" if c == r else "f-chip hot"}[kind]
                f.rect(x + c * cell, y + r * 26, cell, cell, cls)

    for i, (name, before, after) in enumerate(panels):
        x = 12 + i * 240
        f.rect(x, 8, 220, 180, "f-panel")
        f.tag(x + 110, 18, name, "middle")
        f.text(x + 82, 62, "before", "f-lbl small mute", "middle")
        f.text(x + 172, 62, "after", "f-lbl small mute", "middle")
        block(x + 48, 72, before, True)
        f.wire([(x + 122, 118), (x + 134, 118)])
        block(x + 138, 72, after, False)
    f.swatch(12, 216, "f-chip hot", "arrived over the network")
    f.rect(260, 205, 14, 14, "f-chip ghost")
    f.text(282, 217, "not held", "f-lbl small")
    f.text(12, 240, "In all-reduce and reduce-scatter, every marigold square is a sum over the four GPUs.",
           "f-lbl small mute")
    return f


# The animation: ZeRO stage 3 for one layer on four GPUs.
FRAMES = [
    # (network label, weights, gradient, layer status, caption)
    ("", "own", "none", "idle",
     "At rest. Each GPU holds one quarter of the layer's weights and of the optimizer state."),
    ("all-gather", "gathered", "none", "idle",
     "All-gather. Every GPU sends its quarter and receives the other three."),
    ("", "full", "none", "forward",
     "Forward. With the whole layer in hand, each GPU runs it on its own batch."),
    ("", "own", "none", "idle",
     "Free. The three borrowed quarters are dropped as soon as the layer has run."),
    ("all-gather", "gathered", "none", "idle",
     "The backward pass reaches the layer, and the same all-gather is paid a second time."),
    ("", "full", "local", "backward",
     "Backward. Each GPU now has a whole gradient for the layer, from its own batch."),
    ("reduce-scatter", "full", "share", "idle",
     "Reduce-scatter. The four gradients are summed, and each GPU receives one quarter of the sum."),
    ("", "own", "used", "update",
     "Free the weights again. Each GPU updates its own quarter with its quarter of the gradient."),
]


def zero3_frame(step: int) -> Fig:
    net, weights, gradient, status, _ = FRAMES[step]
    f = Fig(720, 306, "ZeRO stage 3 for one layer on four GPUs")
    f.rect(24, 30, 672, 18, "f-cell hot" if net else "f-cell mask")
    f.o.append('<rect x="24" y="30" width="672" height="18" fill="none" stroke="var(--ink)" stroke-width="1.4"/>')
    f.text(360, 20, f"the links between GPUs: {net}" if net else "the links between GPUs: quiet",
           "f-lbl small" if net else "f-lbl small mute", "middle")
    cell = 34
    for i in range(4):
        x = 24 + i * 174
        f.wire([(x + 75, 48), (x + 75, 62)], arrow=False)
        f.rect(x, 62, 150, 26, "f-box dark")
        f.text(x + 75, 80, f"GPU {i}", "f-lbl inv", "middle")
        rows = (("weights", weights, 116), ("gradient", gradient, 176), ("optimizer state", "opt", 236))
        for label, state, y in rows:
            f.text(x + 7, y - 6, label, "f-lbl small mute")
            for c in range(4):
                own = c == i
                cls = {"own": "f-chip" if own else "f-chip ghost",
                       "gathered": "f-chip" if own else "f-chip hot",
                       "full": "f-chip", "none": "f-chip ghost", "local": "f-chip",
                       "share": "f-chip hot" if own else "f-chip ghost",
                       "used": "f-chip" if own else "f-chip ghost",
                       "opt": "f-box soft" if own else "f-chip ghost"}[state]
                f.rect(x + 7 + c * cell, y, cell, 22, cls)
        words = {"idle": "layer: waiting", "forward": "layer: forward", "backward": "layer: backward",
                 "update": "Adam on its quarter"}[status]
        f.rect(x + 7, 272, 136, 24, "f-chip" if status == "idle" else "f-box dark")
        f.text(x + 75, 289, words, "f-lbl small" if status == "idle" else "f-lbl small inv", "middle")
    return f


def _f(mode_rows: list, key: str) -> dict:
    """One number for each way of training in script 05, under a short name."""
    short = {"hybrid": "hybrid", "one unit": "whole", "kept": "keep", "FSDP": "fsdp",
             "data parallelism": "ddp"}
    return {next(v for k, v in short.items() if k in r["name"]): r[key] for r in mode_rows}


def figures(result) -> dict:
    g2, g8 = (result("a100", CH, f"03_zero_stages_g{g}")["rows"][:4] for g in (2, 8))
    P = result("a100", CH, "03_zero_stages_g8")["parameters"]
    c8 = result("a100", CH, "02_collectives_g8")
    p2, p8 = (_f(result("a100", CH, f"05_fsdp_g{g}")["rows"], "peak") for g in (2, 8))
    return {
        "c05_waste": waste(),
        "c05_stages": stages(),
        "c05_collectives": collectives(),
        "c05_step": flow("One step of ZeRO stage 3, for one unit", [
            ("Gather the weights", "an all-gather of every GPU's share"),
            ("Run the unit forward", "on this GPU's batch"),
            ("Release the weights", "back to one share"),
            ("Gather them again", "the backward pass needs them"),
            ("Run the unit backward", "a whole gradient, from this batch"),
            ("Reduce-scatter the gradient", "keep one share of the sum"),
            ("Update its own share", "Adam on 1/G of the unit")]),
        "c05_memory": charts.line_chart(
            "Bytes per parameter held by one GPU, measured", SHORT,
            [("2 GPUs", [r["held"] / P for r in g2], "a"),
             ("8 GPUs", [r["held"] / P for r in g8], "b")],
            "bytes per parameter held by one GPU", "what is shared out", unit="bytes", fmt="{:.1f}",
            end_labels=False),
        "c05_step_time": charts.bar_chart(
            "Time of one training step under each stage on 8 GPUs, measured", SHORT,
            [r["step_ms"] for r in g8], "milliseconds per step, 8 GPUs", "what is shared out",
            fmt="{:.1f}"),
        "c05_collective_ms": charts.bar_chart(
            "Time of each collective on 1 GB with 8 GPUs",
            ["all-reduce", "reduce-scatter", "all-gather"],
            [c8["ms"][k] for k in ("all-reduce", "reduce-scatter", "all-gather")],
            "milliseconds", "collective on a 1 GB vector, 8 GPUs", fmt="{:.1f}"),
        "c05_fsdp_memory": charts.bar_chart(
            "Peak memory on one GPU: data parallelism against FSDP",
            ["DP, 2 GPUs", "FSDP, 2 GPUs", "DP, 8 GPUs", "FSDP, 8 GPUs"],
            [p2["ddp"] / GB, p2["fsdp"] / GB, p8["ddp"] / GB, p8["fsdp"] / GB],
            "GB at the highest point of a step", "how the model is trained", fmt="{:.1f}"),
    }


def animations(result) -> dict:
    return {"c05_zero3": [(zero3_frame(i), FRAMES[i][4]) for i in range(len(FRAMES))]}


PANELS = {
    "c05_step": ("c05_step", f"{D}/zero.py",
                 ("# Forward, one unit at a time.", "fetch what the others updated"),
                 {1: ["gather(i, then=i + 1)"],
                  2: ["x = x.detach()", "out = u.module(x)", "tape.append"],
                  3: ["u.release()"],
                  4: ["gather(i, then=i - 1)"],
                  5: ["loss.backward()", "out.backward(upstream)", "u.take_gradient()"],
                  6: ["reduce_scatter(u.g"],
                  7: ["adam_update("]},
                 "code-wide"),
}

LISTINGS = {
    "c05_bytes": (f"{D}/zero.py", "bytes_per_parameter"),
    "c05_adam": (f"{D}/zero.py", "adam_update"),
    "c05_unit": (f"{D}/zero.py", ("def release(self)", "self.flat.numel() * 4)")),
    "c05_gather": (f"{D}/zero.py", ("pending = {}", "work.wait()")),
    "c05_fsdp": (f"{D}/05_fsdp.py", "wrap"),
}


def _run(script: str, gpus: int) -> str:
    return f"uv run torchrun --nproc_per_node={gpus} {D}/{script}.py"


OUTPUTS = {
    "c05_bytes": ("a100", CH, "01_bytes_per_gpu"),
    "c05_collectives_g4": ("a100", CH, "02_collectives_g4", ("start: every GPU", "GPU 3 holds"),
                           _run("02_collectives", 4)),
    "c05_collectives_g8": ("a100", CH, "02_collectives_g8", ("the same calls", "GB per second"),
                           _run("02_collectives", 8)),
    "c05_stages_g8": ("a100", CH, "03_zero_stages_g8", None, _run("03_zero_stages", 8)),
    "c05_overlap_g8": ("a100", CH, "04_overlap_g8", None, _run("04_overlap", 8)),
    "c05_fsdp_g8": ("a100", CH, "05_fsdp_g8", None, _run("05_fsdp", 8)),
    "c05_spark": ("spark", CH, "03_zero_stages_g2", None, _run("03_zero_stages", 2)),
}


def _gap(x: float) -> str:
    """A small difference as a plain decimal with one significant digit."""
    if x == 0:
        return "exactly zero"
    digits = len(f"{x:.0e}".split("e-")[1].lstrip("0"))
    places = int(f"{x:.0e}".split("e-")[1])
    return f"{x:.{places}f}" if digits else str(x)


def variables(result) -> dict:
    v: dict = {}
    b = result("a100", CH, "01_bytes_per_gpu")
    v["big"] = {f"s{i}": f"{gb:.0f}" for i, gb in enumerate(b["big_gb"])}
    for g in (2, 8):
        z = result("a100", CH, f"03_zero_stages_g{g}")
        rows, P = z["rows"], z["parameters"]
        dp, s2, s3, again = rows[0], rows[2], rows[3], rows[4]
        entry = {
            **{f"s{r['stage']}": {
                "held": f"{r['held'] / GB:.2f}", "per": f"{r['held'] / P:.2f}",
                "peak": f"{r['peak'] / GB:.2f}", "ms": f"{r['step_ms']:.1f}",
                "gap": _gap(r["gap"]), "typical": _gap(r["typical"]),
            } for r in rows[:4]},
            "again": _gap(again["gap"]),
            "extra_mb": f"{(dp['held'] - 16 * P) / 2**20:.0f}",
            "held_ratio": f"{dp['held'] / s3['held']:.1f}",
            "peak_ratio": f"{dp['peak'] / s3['peak']:.1f}",
            "activations": f"{(s2['peak'] - s2['held']) / GB:.1f}",
            "s3_minus_s2": f"{s3['step_ms'] - s2['step_ms']:.1f}",
            "dp_minus_s2": f"{dp['step_ms'] - s2['step_ms']:.1f}",
        }
        c = result("a100", CH, f"02_collectives_g{g}")
        ms = c["ms"]
        pair = ms["reduce-scatter"] + ms["all-gather"]
        entry["coll"] = {
            "all_reduce": f"{ms['all-reduce']:.1f}", "reduce_scatter": f"{ms['reduce-scatter']:.1f}",
            "all_gather": f"{ms['all-gather']:.1f}", "pair": f"{pair:.1f}",
            "ratio": f"{ms['all-reduce'] / pair:.2f}",
            "rate": f"{c['sent_gb'] / ms['all-gather'] * 1000:.0f}",
            "sent_gb": f"{c['sent_gb']:.2f}",
            "weights_ms": f"{ms['all-gather'] * 4 * P / GB:.1f}",
        }
        o = result("a100", CH, f"04_overlap_g{g}")["rows"]
        entry["overlap"] = {
            "s2": f"{o[0]['step_ms']:.1f}", "plain": f"{o[1]['step_ms']:.1f}",
            "lapped": f"{o[2]['step_ms']:.1f}",
            "saved": f"{o[1]['step_ms'] - o[2]['step_ms']:.1f}",
            "percent": f"{abs(o[2]['step_ms'] / o[1]['step_ms'] - 1) * 100:.0f}",
            "plain_peak": f"{o[1]['peak'] / GB:.2f}", "lapped_peak": f"{o[2]['peak'] / GB:.2f}",
            "extra_mb": f"{(o[2]['peak'] - o[1]['peak']) / 2**20:.0f}",
        }
        f = result("a100", CH, f"05_fsdp_g{g}")
        FP = f["parameters"]
        held, peak, step = (_f(f["rows"], k) for k in ("held", "peak", "step_ms"))
        entry["fsdp"] = {
            **{m: {"held": f"{held[m] / GB:.1f}", "per": f"{held[m] / FP:.2f}",
                   "peak": f"{peak[m] / GB:.1f}", "ms": f"{step[m]:.0f}"} for m in held},
            "peak_ratio": f"{peak['ddp'] / peak['fsdp']:.1f}",
            "held_ratio": f"{held['ddp'] / held['fsdp']:.1f}",
            "activations": f"{(peak['ddp'] - held['ddp']) / GB:.0f}",
            "keep_extra": f"{(peak['keep'] - peak['fsdp']) / GB:.1f}",
        }
        v[f"g{g}"] = entry
    z = result("a100", CH, "03_zero_stages_g8")
    f = result("a100", CH, "05_fsdp_g8")
    v["model"] = {"millions": f"{z['parameters'] / 1e6:.0f}", "sequences": z["sequences"],
                  "tokens": z["tokens"], "steps": z["steps"],
                  "weights_gb": f"{4 * z['parameters'] / GB:.2f}"}
    v["large"] = {"billions": f"{f['parameters'] / 1e9:.2f}", "sequences": f["sequences"],
                  "tokens": f["tokens"], "state_gb": f"{16 * f['parameters'] / GB:.1f}",
                  "weights_gb": f"{4 * f['parameters'] / GB:.1f}"}
    return {"c05": v}
