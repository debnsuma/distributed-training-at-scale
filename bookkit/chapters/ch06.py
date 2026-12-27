"""Chapter 6, tensor parallelism: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.svg import Fig

CH = "06-tensor-parallelism"
GB = 2**30
DEGREES = (1, 2, 4, 8)
CELL = 30  # side of one number in a drawn matrix


# Small drawing helpers shared by the figures of this chapter.

def grid(f: Fig, x, y, rows, cls="f-cell"):
    """A matrix of numbers, one square cell each. A cell holding None is drawn empty."""
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            f.rect(x + c * CELL, y + r * CELL, CELL, CELL, cls if v is not None else "f-cell mask")
            if v is not None:
                f.text(x + c * CELL + CELL / 2, y + r * CELL + CELL / 2 + 4.5, v, "f-mono", "middle")
    w, h = len(rows[0]) * CELL, len(rows) * CELL
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" class="f-wire"/>')
    return w, h


def glyph(f: Fig, x, y, t):
    f.text(x, y + 5, t, "f-lbl head", "middle")


def lane(f: Fig, x, y, w, h, title):
    f.rect(x, y, w, h, "f-panel")
    f.text(x + 12, y + 22, title, "f-lbl head")


def vertical(f: Fig, x, y, t, cls="f-lbl small"):
    """Text reading upwards, centred on (x, y)."""
    f.text(x, y, t, cls, "middle")
    f.o[-1] = f.o[-1].replace("<text ", f'<text transform="rotate(-90 {x:g} {y:g})" ', 1)


def legend(f: Fig, x, y, entries) -> Fig:
    """Name the lines of a chart in a corner the lines do not cross."""
    for i, (label, cls) in enumerate(entries):
        yy = y + i * 22
        f.o.append(f'<polyline points="{x:g},{yy:g} {x + 26:g},{yy:g}" class="f-series {cls}"/>')
        f.o.append(f'<circle cx="{x + 13:g}" cy="{yy:g}" r="4" class="f-dot {cls}"/>')
        f.text(x + 36, yy + 4, label, "f-tick strong")
    return f


def cols(matrix, a, b):
    return [row[a:b] for row in matrix]


# What sharding cannot shrink.

def smallest_job() -> Fig:
    """What one GPU needs to push one sequence through one layer, sharded and tensor-parallel."""
    f = Fig(720, 250, "What one of four GPUs needs to run one layer on one sequence")
    full, x1, x2 = 200, 210, 500
    f.text(x1, 28, "state sharded, layer computed whole", "f-lbl")
    f.text(x2, 28, "tensor parallelism", "f-lbl")
    rows = [("the layer's weights", "while the layer runs"),
            ("the activations", "inside the layer"),
            ("the arithmetic", "of the layer")]
    for i, (title, sub) in enumerate(rows):
        y = 50 + i * 58
        f.text(20, y + 16, title, "f-lbl")
        f.text(20, y + 33, sub, "f-lbl small mute")
        f.rect(x1, y, full, 34, "f-cell")
        f.o.append(f'<rect x="{x1}" y="{y}" width="{full}" height="34" fill="none" class="f-wire"/>')
        f.text(x1 + full / 2, y + 22, "all of it", "f-lbl small", "middle")
        f.rect(x2, y, full, 34, "f-chip ghost")
        f.rect(x2, y, full / 4, 34, "f-cell hot")
        f.o.append(f'<rect x="{x2}" y="{y}" width="{full / 4:g}" height="34" fill="none" class="f-wire"/>')
        f.text(x2 + full / 4 + 10, y + 22, "a quarter", "f-lbl small")
    f.text(20, 236, "Sharding stores a quarter of the weights on each GPU, but gathers the whole "
           "layer to compute with it.", "f-lbl small mute")
    return f


# The two cuts, on the numbers of script 01.

def column_cut(r: dict) -> Fig:
    """x @ W1 with W1 cut by columns across two GPUs."""
    f = Fig(720, 372, "A matrix multiplication with the weight cut by columns")
    x, W1, parts = [r["x"]], r["W1"], r["h_parts"]
    lane(f, 20, 16, 680, 132, "One GPU")
    f.tag(190, 34, "x", "middle")
    grid(f, 160, 75, x)
    glyph(f, 245, 90, "*")
    f.tag(330, 34, "W1", "middle")
    grid(f, 270, 60, W1)
    glyph(f, 415, 90, "=")
    f.tag(500, 34, "h", "middle")
    grid(f, 440, 75, [r["h"]])
    for g in range(2):
        px = 20 + g * 350
        lane(f, px, 164, 330, 132, f"GPU {g}")
        f.tag(px + 60, 196, "x", "middle")
        grid(f, px + 30, 237, x)
        glyph(f, px + 112, 252, "*")
        f.tag(px + 165, 196, f"W1[:, {2 * g}:{2 * g + 2}]", "middle")
        grid(f, px + 135, 222, cols(W1, 2 * g, 2 * g + 2))
        glyph(f, px + 218, 252, "=")
        f.tag(px + 270, 196, f"h[{2 * g}:{2 * g + 2}]", "middle")
        grid(f, px + 240, 237, [parts[g]])
    f.text(20, 332, "The slices, side by side:", "f-lbl")
    grid(f, 200, 312, [parts[0]])
    grid(f, 266, 312, [parts[1]])
    f.text(340, 332, "is h. No number crossed from one GPU to the other.", "f-lbl")
    f.text(20, 362, "Every GPU needs all of x. Each produces its own columns of the output.",
           "f-lbl small mute")
    return f


def row_cut(r: dict) -> Fig:
    """a @ W2 with W2 cut by rows across two GPUs, ending in the sum."""
    f = Fig(720, 438, "A matrix multiplication with the weight cut by rows")
    a, W2, parts = r["a"], r["W2"], r["y_parts"]
    lane(f, 20, 16, 680, 176, "One GPU")
    f.tag(220, 34, "a", "middle")
    grid(f, 160, 105, [a])
    glyph(f, 305, 120, "*")
    f.tag(360, 34, "W2", "middle")
    grid(f, 330, 60, W2)
    glyph(f, 415, 120, "=")
    f.tag(470, 34, "y", "middle")
    grid(f, 440, 105, [r["y"]])
    for g in range(2):
        px = 20 + g * 350
        lane(f, px, 208, 330, 132, f"GPU {g}")
        f.tag(px + 60, 240, f"a[{2 * g}:{2 * g + 2}]", "middle")
        grid(f, px + 30, 281, [a[2 * g:2 * g + 2]])
        glyph(f, px + 112, 296, "*")
        f.tag(px + 165, 240, f"W2[{2 * g}:{2 * g + 2}]", "middle")
        grid(f, px + 135, 266, W2[2 * g:2 * g + 2])
        glyph(f, px + 218, 296, "=")
        f.tag(px + 270, 240, f"term {g}", "middle")
        grid(f, px + 240, 281, [parts[g]], "f-cell hot")
    f.text(20, 380, "The terms, added:", "f-lbl")
    grid(f, 160, 360, [parts[0]], "f-cell hot")
    glyph(f, 240, 375, "+")
    grid(f, 260, 360, [parts[1]], "f-cell hot")
    glyph(f, 340, 375, "=")
    grid(f, 360, 360, [r["y"]])
    f.text(436, 380, "is y. This sum is an all-reduce.", "f-lbl")
    f.text(20, 426, "Every GPU needs only its slice of a. Each produces a full-width term, "
           "and the marigold terms must cross the link.", "f-lbl small mute")
    return f


# The animation: one input through a column cut, an activation and a row cut.

def pair_frame(r: dict, s: int) -> Fig:
    f = Fig(770, 318, "One input through a column-cut layer and a row-cut layer on two GPUs")
    x, W1, W2 = [r["x"]], r["W1"], r["W2"]
    empty = [[None, None]]
    f.rect(648, 30, 22, 250, "f-cell hot" if s == 4 else "f-cell mask")
    f.o.append('<rect x="648" y="30" width="22" height="250" fill="none" class="f-wire"/>')
    vertical(f, 663.5, 155, "all-reduce")
    for g in range(2):
        y0 = 30 + g * 130
        f.rect(20, y0, 618, 120, "f-panel")
        f.rect(680, y0, 76, 120, "f-panel")
        f.text(30, y0 + 68, f"GPU {g}", "f-lbl head")
        vec, mat = y0 + 60, y0 + 45
        f.tag(130, y0 + 12, "x", "middle")
        grid(f, 100, vec, x)
        glyph(f, 175, vec + 15, "*")
        f.tag(220, y0 + 12, f"W1[:,{2 * g}:{2 * g + 2}]", "middle")
        grid(f, 190, mat, cols(W1, 2 * g, 2 * g + 2))
        glyph(f, 265, vec + 15, "=")
        f.tag(310, y0 + 12, "h slice", "middle")
        grid(f, 280, vec, [r["h_parts"][g]] if s >= 1 else empty,
             "f-cell cached" if s == 1 else "f-cell")
        f.wire([(342, vec + 15), (378, vec + 15)])
        f.text(360, vec + 6, "relu", "f-tick strong", "middle")
        f.tag(410, y0 + 12, "a slice", "middle")
        grid(f, 380, vec, [r["a_parts"][g]] if s >= 2 else empty,
             "f-cell cached" if s == 2 else "f-cell")
        glyph(f, 455, vec + 15, "*")
        f.tag(500, y0 + 12, f"W2[{2 * g}:{2 * g + 2}]", "middle")
        grid(f, 470, mat, W2[2 * g:2 * g + 2])
        glyph(f, 545, vec + 15, "=")
        f.tag(590, y0 + 12, f"term {g}", "middle")
        grid(f, 560, vec, [r["y_parts"][g]] if s >= 3 else empty,
             "f-cell cached" if s == 3 else "f-cell hot" if s == 4 else "f-cell")
        f.wire([(620, vec + 15), (647, vec + 15)], arrow=s >= 4)
        f.wire([(670, vec + 15), (687, vec + 15)], arrow=s >= 5)
        f.tag(718, y0 + 12, "y", "middle")
        grid(f, 688, vec, [r["y"]] if s >= 5 else empty, "f-cell cached")
    f.text(20, 304, "Light amber: just computed on that GPU. Marigold: crossing the link "
           "between the GPUs.", "f-lbl small mute")
    return f


def pair_frames(r: dict) -> list:
    y = ", ".join(str(v) for v in r["y"])
    captions = [
        "Both GPUs start with the same input x. Each holds two columns of W1 and two rows of W2.",
        "Column cut: each GPU multiplies x by its own columns of W1 and gets its slice of h. Nothing is sent.",
        "The activation works on one number at a time, so each GPU applies it to its own slice.",
        "Row cut: each GPU multiplies its slice by its own rows of W2. The result is full width, but only one term of y.",
        "All-reduce: the two terms cross the link. It is the only communication in the pair of layers.",
        f"Both GPUs now hold y = [{y}], the answer one GPU would have computed alone.",
    ]
    return [(pair_frame(r, s), captions[s]) for s in range(len(captions))]


# Attention, cut along its heads.

def heads_cut() -> Fig:
    f = Fig(720, 330, "Attention cut along its heads across two GPUs")
    side, band = 96, 24
    names = ("W_q", "W_k", "W_v", "W_o")
    for i, name in enumerate(names):
        x, y = 150 + i * 140, 56
        by_rows = name == "W_o"
        for hd in range(4):
            cls = "f-cell" if hd < 2 else "f-cell mask"
            if by_rows:
                f.rect(x, y + hd * band, side, band, cls)
                f.text(x + side + 8, y + hd * band + 16, hd, "f-tick")
            else:
                f.rect(x + hd * band, y, band, side, cls)
                f.text(x + hd * band + band / 2, y + side + 14, hd, "f-tick", "middle")
        f.o.append(f'<rect x="{x}" y="{y}" width="{side}" height="{side}" fill="none" class="f-wire"/>')
        if by_rows:
            f.line(x - 6, y + 2 * band, x + side + 3, y + 2 * band, "f-axis")
        else:
            f.line(x + 2 * band, y - 6, x + 2 * band, y + side + 3, "f-axis")
        f.tag(x + side / 2, 24, name, "middle")
    f.text(20, 92, "the numbers are", "f-lbl small mute")
    f.text(20, 110, "the heads that", "f-lbl small mute")
    f.text(20, 128, "use each band", "f-lbl small mute")
    f.swatch(150, 196, "f-cell", "GPU 0: heads 0 and 1")
    f.swatch(340, 196, "f-cell mask", "GPU 1: heads 2 and 3")
    f.rect(600, 214, 22, 100, "f-cell hot")
    f.o.append('<rect x="600" y="214" width="22" height="100" fill="none" class="f-wire"/>')
    vertical(f, 615.5, 264, "all-reduce")
    for g in range(2):
        y = 214 + g * 54
        f.text(20, y + 28, f"GPU {g}", "f-lbl head")
        boxes = [(84, 104, "norm output", "whole"),
                 (206, 110, "Q, K, V", f"heads {2 * g} and {2 * g + 1}"),
                 (334, 128, "attention", "inside each head"),
                 (480, 96, "* W_o", "its rows")]
        for j, (bx, bw, title, sub) in enumerate(boxes):
            f.box(bx, y, bw, 46, title, sub)
            nxt = boxes[j + 1][0] if j + 1 < len(boxes) else 600
            f.wire([(bx + bw, y + 23), (nxt - 1, y + 23)])
        f.wire([(622, y + 23), (645, y + 23)])
        f.box(646, y, 60, 46, "sum")
    return f


# A whole block: where the all-reduces sit, forward and backward.

def block_flow() -> Fig:
    steps = [("Norm, input shared", "the same on every GPU", "bwd"),
             ("Q, K, V by columns", "own heads only", ""),
             ("Attention", "inside own heads", ""),
             ("W_o by rows, add", "terms summed", "fwd"),
             ("Norm, input shared", "the same on every GPU", "bwd"),
             ("Gate, up by columns", "own slice, activation", ""),
             ("Down by rows, add", "terms summed", "fwd")]
    bw, bh, gap, x = 186, 50, 20, 40
    cw = 86  # wide enough for the words "all-reduce" with air on both sides
    c1, c2 = x + bw + 12, x + bw + 12 + cw + 10
    f = Fig(c2 + cw + 12, 56 + len(steps) * (bh + gap), "One transformer block under tensor parallelism")
    f.text(c1 + cw / 2, 16, "forward", "f-lbl small", "middle")
    f.text(c2 + cw / 2, 16, "backward", "f-lbl small", "middle")
    for i, (title, sub, where) in enumerate(steps):
        y = 30 + i * (bh + gap)
        with f.step(i + 1):
            f.box(x, y, bw, bh, title, sub)
            f.badge(x - 24, y + bh / 2, i + 1)
        if i < len(steps) - 1:
            f.wire([(x + bw / 2, y + bh), (x + bw / 2, y + bh + gap - 1)])
        for col, key in ((c1, "fwd"), (c2, "bwd")):
            if where == key:
                f.rect(col, y + 10, cw, 30, "f-chip hot")
                f.text(col + cw / 2, y + 30, "all-reduce", "f-lbl small", "middle")
            else:
                f.rect(col, y + 10, cw, 30, "f-chip ghost")
    f.text(x - 30, 44 + len(steps) * (bh + gap), "Marigold: the step uses the network in that pass.",
           "f-lbl small mute")
    return f


# Builders the build script looks for.

def _scaling(result) -> dict:
    return {g: result("a100", CH, f"03_scaling_g{g}") for g in DEGREES}


def figures(result) -> dict:
    tiny = result("a100", CH, "01_split_a_matmul")
    runs = _scaling(result)
    cost = {g: result("a100", CH, f"04_allreduce_cost_g{g}") for g in (2, 8)}
    labels = [str(g) for g in DEGREES]
    peak = [runs[g]["fp32"]["peak"] / GB for g in DEGREES]
    speed = {p: [runs[1][p]["step_ms"] / runs[g][p]["step_ms"] for g in DEGREES]
             for p in ("fp32", "bf16")}
    share = {p: [100 * runs[g][p]["allreduce_ms"] / runs[g][p]["step_ms"] for g in DEGREES]
             for p in ("fp32", "bf16")}
    return {
        "c06_smallest_job": smallest_job(),
        "c06_column_cut": column_cut(tiny),
        "c06_row_cut": row_cut(tiny),
        "c06_heads": heads_cut(),
        "c06_block": block_flow(),
        "c06_memory": legend(charts.line_chart(
            "Peak memory on one GPU against the number of GPUs the model is cut across", labels,
            [("measured", peak, "a"), ("if everything were cut", [peak[0] / g for g in DEGREES], "b")],
            "GB at the peak, on one GPU", "GPUs the model is cut across", unit="GB", fmt="{:.1f}",
            end_labels=False), 310, 62, [
                (f"measured: {peak[-1]:.1f} GB on {DEGREES[-1]} GPUs", "a"),
                (f"if everything were cut: {peak[0] / DEGREES[-1]:.1f} GB", "b")]),
        "c06_speedup": legend(charts.line_chart(
            "How many times faster a training step is than on one GPU", labels,
            [("32-bit", speed["fp32"], "a"), ("16-bit", speed["bf16"], "b")],
            "times faster than one GPU", "GPUs the model is cut across", unit="times", fmt="{:.1f}",
            end_labels=False), 96, 62, [
                (f"32-bit: {speed['fp32'][-1]:.1f} times on {DEGREES[-1]} GPUs", "a"),
                (f"16-bit: {speed['bf16'][-1]:.1f} times on {DEGREES[-1]} GPUs", "b")]),
        "c06_share": charts.line_chart(
            "Share of a training step spent inside all-reduce", labels,
            [("32-bit", share["fp32"], "a"), ("16-bit", share["bf16"], "b")],
            "% of the step inside all-reduce", "GPUs the model is cut across", unit="%", fmt="{:.0f}"),
        "c06_allreduce": legend(charts.line_chart(
            "Tensor size divided by the time of one all-reduce",
            [f"{r['mb']:,} MB" for r in cost[2]["rows"]],
            [("2 GPUs", [r["gb_per_s"] for r in cost[2]["rows"]], "a"),
             ("8 GPUs", [r["gb_per_s"] for r in cost[8]["rows"]], "b")],
            "GB of tensor per second", "size of the tensor being all-reduced", unit="GB/s",
            fmt="{:.0f}", end_labels=False), 392, 224, [
                (f"2 GPUs, up to {max(r['gb_per_s'] for r in cost[2]['rows']):.0f} GB/s", "a"),
                (f"8 GPUs, up to {max(r['gb_per_s'] for r in cost[8]['rows']):.0f} GB/s", "b")]),
    }


def animations(result) -> dict:
    return {"c06_pair": pair_frames(result("a100", CH, "01_split_a_matmul"))}


PANELS = {
    "c06_block": ("c06_block", "code/06-tensor-parallelism/tensor_parallel.py", "Block.forward",
                  {1: ["self.norm1(x)"], 2: ["self.to_heads(h @ W)"],
                   3: ["attend(q, k, v", "a.transpose"], 4: ["a @ self.W_o"],
                   5: ["self.norm2(x)"], 6: ["h @ self.W_gate", "F_.silu(gate)"],
                   7: ["mid @ self.W_down", "sum_outputs(y"]},
                  "code-wide"),
}

LISTINGS = {
    "c06_cuts": ("code/06-tensor-parallelism/tensor_parallel.py",
                 ("def column_split", "for x_slice, W_slice in slices]")),
    "c06_edges": ("code/06-tensor-parallelism/tensor_parallel.py",
                  ("class ShareInput", "SumOutputs.apply(part)")),
    "c06_loss": ("code/06-tensor-parallelism/tensor_parallel.py", "cross_entropy_cut"),
    "c06_lookup": ("code/06-tensor-parallelism/tensor_parallel.py", "Model.look_up"),
    "c06_init": ("code/06-tensor-parallelism/tensor_parallel.py", "Block.__init__"),
    "c06_all_reduce": ("code/06-tensor-parallelism/tensor_parallel.py",
                       ("def all_reduce(part", "return total")),
}

_TORCHRUN = "uv run torchrun --nproc_per_node={} code/06-tensor-parallelism/{}.py"
OUTPUTS = {
    "c06_tiny": ("a100", CH, "01_split_a_matmul"),
    "c06_same": ("a100", CH, "02_same_answer_g4", None, _TORCHRUN.format(4, "02_same_answer")),
    "c06_scaling_g1": ("a100", CH, "03_scaling_g1", None, _TORCHRUN.format(1, "03_scaling")),
    "c06_scaling_g8": ("a100", CH, "03_scaling_g8", None, _TORCHRUN.format(8, "03_scaling")),
    "c06_allreduce_g8": ("a100", CH, "04_allreduce_cost_g8", None,
                         _TORCHRUN.format(8, "04_allreduce_cost")),
    "c06_ends_g8": ("a100", CH, "05_cut_the_ends_g8", None,
                    _TORCHRUN.format(8, "05_cut_the_ends")),
    "c06_one_share": ("a100", CH, "06_one_share"),
}


def _vec(values) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def variables(result) -> dict:
    t = result("a100", CH, "01_split_a_matmul")
    same = result("a100", CH, "02_same_answer_g4")
    runs = _scaling(result)
    cost = {g: {r["mb"]: r for r in result("a100", CH, f"04_allreduce_cost_g{g}")["rows"]}
            for g in (2, 8)}
    links = result("a100", "01-cluster", "02_link_bandwidth")
    link, host = links["gpu_to_gpu"], links["gpu_to_host"]
    one, top = runs[1], runs[max(DEGREES)]
    act_mb = top["batch"] * top["tokens"] * top["width"] * 4 / 2**20

    v: dict = {
        "t": {
            "x": _vec(t["x"]), "h": _vec(t["h"]), "a": _vec(t["a"]), "y": _vec(t["y"]),
            **{f"{k}{g}": _vec(t[f"{k}_parts"][g]) for k in "hay" for g in (0, 1)},
            "h_first": " + ".join(f"{a} * {row[0]}" for a, row in zip(t["x"], t["W1"], strict=True))
                       + f" = {t['h'][0]}",
        },
        "same": {
            "gpus": same["gpus"], "layers": same["layers"],
            "parameters": f"{same['parameters']:,}", "per_gpu": f"{same['parameters_per_gpu']:,}",
            "per_gpu_pct": f"{100 * same['parameters_per_gpu'] / same['parameters']:.0f}",
            "forward_calls": same["forward_calls"], "backward_calls": same["backward_calls"],
            "worst_millionths": f"{1e6 * max(same['output_gap'], same['gradient_gap']):.1f}",
            "scale": f"{same['output_scale']:.1f}",
        },
        "batch": one["batch"], "tokens": f"{one['tokens']:,}", "layers": one["layers"],
        "act_mb": f"{act_mb:.0f}",
        "calls_per_layer": top["fp32"]["calls"] // top["layers"],
        "host_ratio": f"{link / host:.0f}",
    }
    for g in DEGREES:
        r = runs[g]
        entry = {
            "params_b": f"{r['parameters_per_gpu'] / 1e9:.2f}",
            "params_pct": f"{100 * r['parameters_per_gpu'] / r['parameters']:.0f}",
            "weights": f"{r['weights'] / GB:.2f}",
            "ideal_peak": f"{one['fp32']['peak'] / GB / g:.1f}",
            "peak_cut": f"{one['fp32']['peak'] / r['fp32']['peak']:.1f}",
            "held_cut": f"{one['fp32']['held'] / r['fp32']['held']:.1f}",
            "embed_pct": f"{100 * r['embedding'] / r['parameters_per_gpu']:.0f}",
        }
        for p, tag in (("fp32", ""), ("bf16", "16")):
            m = r[p]
            entry |= {
                f"held{tag}": f"{m['held'] / GB:.1f}", f"peak{tag}": f"{m['peak'] / GB:.1f}",
                f"rest{tag}": f"{(m['peak'] - m['held']) / GB:.1f}",
                f"step{tag}": f"{m['step_ms']:,.0f}",
                f"speedup{tag}": f"{one[p]['step_ms'] / m['step_ms']:.1f}",
                f"ar_ms{tag}": f"{m['allreduce_ms']:.0f}",
                f"ar_pct{tag}": f"{100 * m['allreduce_ms'] / m['step_ms']:.0f}",
                f"compute{tag}": f"{m['step_ms'] - m['allreduce_ms']:,.0f}",
                f"compute_cut{tag}": f"{one[p]['step_ms'] / (m['step_ms'] - m['allreduce_ms']):.1f}",
                f"calls{tag}": m["calls"], f"sent{tag}": f"{m['bytes'] / GB:.2f}",
            }
            if m["calls"]:
                entry |= {
                    f"ar_each{tag}": f"{m['allreduce_ms'] / m['calls']:.2f}",
                    f"ar_rate{tag}": f"{m['bytes'] / GB / (m['allreduce_ms'] / 1000):.0f}",
                    f"floor_ms{tag}": f"{m['bytes'] / GB / link * 1000:.0f}",
                    # The same all-reduces on a link `ratio` times slower, as a share of the step.
                    f"host_ms{tag}": f"{m['allreduce_ms'] * link / host:,.0f}",
                    f"eth_ms{tag}": f"{m['allreduce_ms'] * link / 12.5:,.0f}",
                    f"host_times_step{tag}": f"{m['allreduce_ms'] * link / host / m['step_ms']:.1f}",
                }
        v[f"g{g}"] = entry
    for g, rows in cost.items():
        v[f"cost{g}"] = {
            "act_ms": f"{rows[32]['ms']:.2f}", "act_rate": f"{rows[32]['gb_per_s']:.0f}",
            "small_ms": f"{rows[1]['ms']:.2f}", "small_rate": f"{rows[1]['gb_per_s']:.0f}",
            "big_rate": f"{rows[2048]['gb_per_s']:.0f}", "big_ms": f"{rows[2048]['ms']:.1f}",
            "best_rate": f"{link / (2 * (g - 1) / g):.0f}", "factor": f"{2 * (g - 1) / g:g}",
            "big_vs_copy": f"{100 * rows[2048]['gb_per_s'] / link:.0f}",
            "act_vs_copy": f"{link / rows[32]['gb_per_s']:.1f}",
        }
    v["eth_ratio"] = f"{link / 12.5:.0f}"
    # Both ends cut as well, against the ends kept whole, measured in the same run.
    for g in (2, 4, 8):
        e = result("a100", CH, f"05_cut_the_ends_g{g}")
        whole, cut = e["whole"], e["cut"]
        entry = {
            "params_whole": f"{whole['parameters_per_gpu'] / 1e9:.2f}",
            "params_cut": f"{cut['parameters_per_gpu'] / 1e9:.2f}",
            "params_cut_pct": f"{100 * cut['parameters_per_gpu'] / one['parameters']:.1f}",
            "small_pct": f"{100 * e['small_share']:.0f}",
            "loss_gap": f"{1e6 * e['loss_gap']:.1f}", "gradient_gap": f"{1e6 * e['gradient_gap']:.1f}",
            "worst_millionths": f"{1e6 * max(e['loss_gap'], e['gradient_gap']):.1f}",
            "calls_whole": whole["fp32"]["calls"], "calls_cut": cut["fp32"]["calls"],
            "calls_extra": cut["fp32"]["calls"] - whole["fp32"]["calls"],
        }
        for p, tag in (("fp32", ""), ("bf16", "16")):
            a, b = whole[p], cut[p]
            entry |= {
                f"held_whole{tag}": f"{a['held'] / GB:.2f}", f"held_cut{tag}": f"{b['held'] / GB:.2f}",
                f"peak_whole{tag}": f"{a['peak'] / GB:.1f}", f"peak_cut{tag}": f"{b['peak'] / GB:.1f}",
                f"peak_saved{tag}": f"{(a['peak'] - b['peak']) / GB:.1f}",
                f"step_whole{tag}": f"{a['step_ms']:,.0f}", f"step_cut{tag}": f"{b['step_ms']:,.0f}",
                f"step_saved{tag}": f"{a['step_ms'] - b['step_ms']:,.0f}",
                f"step_saved_pct{tag}": f"{100 * (1 - b['step_ms'] / a['step_ms']):.0f}",
                f"speedup_cut{tag}": f"{one[p]['step_ms'] / b['step_ms']:.1f}",
                f"speedup_whole{tag}": f"{one[p]['step_ms'] / a['step_ms']:.1f}",
                f"peak_cut_factor{tag}": f"{one[p]['peak'] / b['peak']:.1f}",
                f"held_cut_factor{tag}": f"{one[p]['held'] / b['held']:.1f}",
                f"ar_ms_cut{tag}": f"{b['allreduce_ms']:.0f}",
                f"compute_cut_factor{tag}":
                    f"{one[p]['step_ms'] / (b['step_ms'] - b['allreduce_ms']):.1f}",
            }
        v[f"ends{g}"] = entry
    # One GPU's share of the work, run alone. Its time fits a + b / G: a part that does not
    # divide and a part that does. Two of the timings give a and b, the others test the fit.
    for machine in ("a100", "spark"):
        rows = {r["gpus"]: r for r in result(machine, CH, "06_one_share")["rows"]}
        top = max(rows)
        entry = {}
        for p, tag in (("fp32", ""), ("bf16", "16")):
            t = {g: rows[g]["whole"][p] for g in rows}
            c = {g: rows[g]["cut"][p] for g in rows if g > 1}
            fixed = (top * t[top] - t[1]) / (top - 1)
            fixed_cut = (top / 2 * c[top] - c[2]) / (top / 2 - 1)
            fit = max(abs(fixed + (t[1] - fixed) / g - t[g]) / t[g] for g in rows)
            fit_cut = max(abs(fixed_cut + (c[2] - fixed_cut) * 2 / g - c[g]) / c[g] for g in c)
            entry |= {
                f"alone{tag}": f"{t[1]:,.0f}", f"share{tag}": f"{t[top]:.0f}",
                f"share_cut{tag}": f"{c[top]:.0f}", f"ideal{tag}": f"{t[1] / top:.0f}",
                f"share_times_ideal{tag}": f"{t[top] / (t[1] / top):.1f}",
                f"fixed{tag}": f"{fixed:.0f}", f"fixed_cut{tag}": f"{fixed_cut:.0f}",
                f"fit_pct{tag}": f"{100 * max(fit, fit_cut):.0f}",
                f"divides{tag}": f"{(t[1] - fixed) / top:.0f}",
                f"saved_by_ends{tag}": f"{t[top] - c[top]:.0f}",
            }
            if machine == "a100":  # a real step on all the GPUs, against the share alone
                real = runs[top][p]
                talk = round(real["step_ms"]) - round(t[top])  # as the text subtracts them
                entry |= {f"talk{tag}": f"{talk}",
                          f"talk_pct{tag}": f"{100 * talk / real['step_ms']:.0f}"}
        v["share" if machine == "a100" else "share_spark"] = entry
    v["scores_gb"] = f"{one['batch'] * one['tokens'] * (one['embedding'] // one['width']) * 4 / GB:.2f}"
    return {"c06": v}
