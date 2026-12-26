"""Chapter 7, sequence parallelism: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "07-sequence-parallelism"
HERE = f"code/{CH}"
GB, MB = 2**30, 2**20
COUNTS = (1, 2, 4, 8)  # the GPU counts the training step was measured on
RH = 16  # height of one token row in the hand-drawn tensors


def outline(f: Fig, x, y, w, h):
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.4"/>')


def rows(f: Fig, x, y, w, fills, labels=None):
    """A tensor drawn as token rows, one fill class (or None for an empty row) per row."""
    for i, cls in enumerate(fills):
        if cls is None:
            continue
        f.rect(x, y + i * RH, w, RH, cls)
        if labels:
            f.text(x + w / 2, y + i * RH + 12, labels[i], "f-tick strong", "middle")
    filled = [i for i, cls in enumerate(fills) if cls is not None]
    if filled:
        outline(f, x, y + filled[0] * RH, w, (filled[-1] - filled[0] + 1) * RH)


def dim(f: Fig, x, y, letter, anchor="middle"):
    f.text(x, y, letter, f"f-dim d{letter}", anchor)


# Figures


def tp_recap() -> Fig:
    """Tensor parallelism on two GPUs: a column-split layer, a row-split layer, one all-reduce."""
    f = Fig(880, 318, "Tensor parallelism: two GPUs each hold half of two weight matrices")
    lanes = (70, 196)
    xs = {"x": 78, "col": 232, "h": 318, "row": 524, "p": 610, "bar": 722, "y": 776}
    four = ["f-cell"] * 4
    for g, y in enumerate(lanes):
        mid = y + 2 * RH
        f.text(12, mid + 5, f"GPU {g}", "f-lbl")
        rows(f, xs["x"], y, 80, four)
        f.wire([(xs["x"] + 80, mid), (xs["col"] - 56, mid)])
        f.op(xs["col"], mid, "column-split", w=110)
        f.wire([(xs["col"] + 55, mid), (xs["h"] - 1, mid)])
        rows(f, xs["h"], y, 128, four)
        f.wire([(xs["h"] + 128, mid), (xs["row"] - 46, mid)])
        f.op(xs["row"], mid, "row-split", w=90)
        f.wire([(xs["row"] + 45, mid), (xs["p"] - 1, mid)])
        rows(f, xs["p"], y, 80, ["f-cell mask"] * 4)
        f.wire([(xs["p"] + 80, mid), (xs["bar"] - 1, mid)])
        f.wire([(xs["bar"] + 22, mid), (xs["y"] - 1, mid)])
        rows(f, xs["y"], y, 80, four)
        dim(f, xs["x"] - 10, mid + 5, "S", "end")
        for key, label in (("x", "D"), ("p", "D"), ("y", "D")):
            dim(f, xs[key] + 40, y + 4 * RH + 17, label)
        f.text(xs["h"] + 64, y + 4 * RH + 17, "F / 2", "f-lbl small", "middle")
    f.rect(xs["bar"], lanes[0] - 8, 22, lanes[1] + 4 * RH + 16 - lanes[0], "f-cell hot")
    for key, w, name in (("x", 80, "input"), ("h", 128, "hidden, my half"), ("p", 80, "partial sum"),
                         ("y", 80, "output")):
        f.tag(xs[key] + w / 2, 14, name, "middle")
    f.text(xs["bar"] + 11, 50, "all-reduce", "f-lbl small", "middle")
    f.text(12, 306, "Each GPU stores half of each matrix and half of the hidden activation. "
           "The input and the output are whole on both.", "f-lbl small mute")
    return f


def leftover() -> Fig:
    """One block under tensor parallelism: which steps still hold a full activation."""
    f = Fig(770, 262, "What tensor parallelism leaves whole in one block")
    bw, gap, x0 = 88, 18, 20
    halves = [
        ("attention", ["layer norm", "q, k, v", "attention", "o", "all-reduce", "dropout", "add"]),
        ("feed-forward", ["layer norm", "up", "GELU", "down", "all-reduce", "dropout", "add"]),
    ]
    full = {"layer norm", "dropout", "add"}
    for r, (name, steps) in enumerate(halves):
        y = 40 + r * 92
        f.text(x0, y - 10, f"{name} half", "f-lbl small mute")
        for i, step in enumerate(steps):
            x = x0 + i * (bw + gap)
            if step == "all-reduce":
                f.op(x + bw / 2, y + 22, step, w=bw, h=44)
            else:
                f.rect(x, y, bw, 44, "f-chip hot" if step in full else "f-box soft")
                f.text(x + bw / 2, y + 27, step, "f-lbl", "middle")
            if i < len(steps) - 1:
                f.wire([(x + bw, y + 22), (x + bw + gap - 1, y + 22)])
    f.swatch(x0, 226, "f-chip hot", "works on every token at full width: the same full copy on every GPU")
    f.swatch(x0, 250, "f-box soft", "a split layer: each GPU holds 1/G of the weights and of what it produces")
    return f


def two_ways() -> Fig:
    """One activation shared between two GPUs by width and by tokens."""
    f = Fig(720, 296, "Two ways to share one activation between two GPUs")
    n, c = 8, 22
    for k, (x, title, by_tokens) in enumerate(((70, "split by width", False),
                                               (430, "split along the sequence", True))):
        y = 70
        f.tag(x + n * c / 2, 10, title, "middle")
        for r in range(n):
            for col in range(n):
                second = (r >= n // 2) if by_tokens else (col >= n // 2)
                f.rect(x + col * c, y + r * c, c, c, "f-cell mask" if second else "f-cell")
        outline(f, x, y, n * c, n * c)
        dim(f, x - 10, y + n * c / 2 + 5, "S", "end")
        dim(f, x + n * c / 2, y + n * c + 18, "D")
        if by_tokens:
            f.text(x + n * c + 12, y + n * c / 4 + 5, "GPU 0", "f-lbl small")
            f.text(x + n * c + 12, y + 3 * n * c / 4 + 5, "GPU 1", "f-lbl small")
        else:
            f.text(x + n * c / 4, y - 16, "GPU 0", "f-lbl small", "middle")
            f.text(x + 3 * n * c / 4, y - 16, "GPU 1", "f-lbl small", "middle")
        f.text(x + n * c / 2, y + n * c + 44,
               "half the tokens, every number of each" if by_tokens
               else "every token, half the numbers of each", "f-lbl small mute", "middle")
        del k
    return f


def pulled_apart() -> Fig:
    """The same exchange done as one all-reduce, and as a reduce-scatter and a later all-gather."""
    f = Fig(860, 262, "An all-reduce pulled apart into a reduce-scatter and an all-gather")
    full, half = 4 * RH, 2 * RH
    for r, (title, y, split) in enumerate((("tensor parallelism alone", 52, False),
                                           ("with sequence parallelism", 190, True))):
        mid = y + full / 2
        f.text(14, y - 22, title, "f-lbl head")
        f.box(14, mid - 22, 110, 44, "row-split", "partial sums")
        f.wire([(124, mid), (147, mid)])
        f.rect(148, mid - 22, 124, 44, "f-chip hot")
        f.text(210, mid + 5, "reduce-scatter" if split else "all-reduce", "f-lbl", "middle")
        f.wire([(272, mid), (299, mid)])
        h = half if split else full
        rows(f, 300, mid - h / 2, 84, ["f-cell"] * (h // RH))
        f.text(394, mid - 4, "layer norm, dropout, add", "f-lbl small")
        f.text(394, mid + 14, "on 2 of 4 tokens" if split else "on all 4 tokens", "f-lbl small mute")
        if split:
            f.wire([(556, mid), (577, mid)])
            f.rect(578, mid - 22, 104, 44, "f-chip hot")
            f.text(630, mid + 5, "all-gather", "f-lbl", "middle")
            f.wire([(682, mid), (707, mid)])
        else:
            f.wire([(556, mid), (707, mid)])
        f.box(708, mid - 22, 138, 44, "column-split", "needs all tokens")
        del r
    return f


def block_memory(trace: dict) -> Fig:
    """The tensors of one block on one GPU, to scale, with and without sequence parallelism."""
    width = trace["tensor"][0]["shape"][-1]

    def parts(rows_):
        doorway = [r for r in rows_ if "split layers" in r["tensor"]]
        between = sum(r["mb"] for r in rows_ if r not in doorway
                      and len(r["shape"]) == 3 and r["shape"][-1] == width)
        gathered = sum(r["mb"] for r in doorway)
        total = sum(r["mb"] * r["copies"] for r in rows_)
        return [("between the split layers", between, "f-cell hot"),
                ("gathered copies", gathered, "f-cell mask"),
                ("inside the split layers", total - between - gathered, "f-cell")]
    bars = (("tensor parallelism", parts(trace["tensor"])),
            ("with sequence parallelism", parts(trace["sequence"])))
    scale = 640 / max(sum(v for _, v, _ in p) for _, p in bars)
    f = Fig(720, 236, "Memory of one block's tensors on one GPU, with and without sequence parallelism")
    for r, (title, segs) in enumerate(bars):
        y = 34 + r * 78
        f.text(20, y - 8, f"{title}: {sum(v for _, v, _ in segs):,.0f} MB", "f-lbl")
        x = 20
        for _, value, cls in segs:
            if not value:
                continue
            w = value * scale
            f.rect(x, y, w, 34, cls)
            outline(f, x, y, w, 34)
            if w > 58:
                f.text(x + w / 2, y + 22, f"{value:,.0f} MB", "f-tick strong", "middle")
            x += w
    f.swatch(20, 196, "f-cell hot", "between the split layers")
    f.swatch(240, 196, "f-cell mask", "gathered copies")
    f.swatch(400, 196, "f-cell", "inside the split layers")
    f.text(20, 224, f"One block on {trace['gpus']} GPUs, a batch of {trace['batch']} sequences of "
           f"{trace['tokens']} tokens, from the shapes in the trace", "f-lbl small mute")
    return f


def legend(f: Fig, names: tuple[str, str]):
    f.swatch(400, 22, "f-bar ink", names[0])
    f.swatch(400, 44, "f-bar", names[1])


NAMES = ("tensor parallelism", "with sequence parallelism")


# The animation: one half of a block on two GPUs


def block_frame(step: int) -> Fig:
    f = Fig(880, 336, "One block on two GPUs with sequence parallelism")
    lanes = (86, 204)
    cols = {"a": (64, 76), "b": (232, 76), "c": (400, 124), "d": (616, 76), "e": (784, 76)}
    heads = {"a": "my tokens", "b": "all tokens", "c": "hidden, my half", "d": "partial sum",
             "e": "my tokens"}
    between = (("a", "b", "all-gather"), ("b", "c", "column-split"), ("c", "d", "row-split"),
               ("d", "e", "reduce-scatter"))
    tokens = ["t0", "t1", "t2", "t3"]
    for key, (x, w) in cols.items():
        f.tag(x + w / 2, 12, heads[key], "middle")
    for a, b, label in between:
        xa, xb = cols[a][0] + cols[a][1], cols[b][0]
        f.text((xa + xb) / 2, 56, label, "f-lbl small mute", "middle")
    for g, y in enumerate(lanes):
        f.text(10, y + 2 * RH + 5, f"GPU {g}", "f-lbl small")
        own = [g * 2, g * 2 + 1]  # the two tokens this GPU keeps
        for x, w in cols.values():
            f.rect(x, y, w, 4 * RH, "f-chip ghost")
        for a, b, _ in between:
            if a in ("b", "c"):  # work that stays on one GPU
                f.wire([(cols[a][0] + cols[a][1] + 6, y + 2 * RH), (cols[b][0] - 7, y + 2 * RH)])

        def draw(key, fills, _y=y):
            x, w = cols[key]
            rows(f, x, _y, w, fills, tokens)

        draw("a", ["f-cell" if i in own else None for i in range(4)])
        if step == 1:
            draw("b", ["f-cell" if i in own else "f-cell hot" for i in range(4)])
        if step >= 2:
            draw("b", ["f-cell"] * 4)
        if step >= 3:
            draw("c", ["f-cell"] * 4)
        if step == 4:
            draw("d", ["f-cell mask"] * 4)
        if step >= 5:
            draw("d", ["f-cell mask" if i in own or step > 5 else "f-cell hot" for i in range(4)])
        if step == 5:
            draw("e", ["f-cell hot" if i in own else None for i in range(4)])
        if step >= 6:
            draw("e", ["f-cell" if i in own else None for i in range(4)])
    # Data crossing from one GPU to the other.
    for moving, a, b in ((1, "a", "b"), (5, "d", "e")):
        if step != moving:
            continue
        xa, xb = cols[a][0] + cols[a][1] + 4, cols[b][0] - 5
        if a == "a":  # each GPU's own two rows go to the same rows on the other GPU
            f.wire([(xa, lanes[0] + RH), (xb, lanes[1] + RH)])
            f.wire([(xa, lanes[1] + 3 * RH), (xb, lanes[0] + 3 * RH)])
        else:  # each GPU sends away the rows that belong to the other
            f.wire([(xa, lanes[0] + 3 * RH), (xb, lanes[1] + 3 * RH)])
            f.wire([(xa, lanes[1] + RH), (xb, lanes[0] + RH)])
    f.swatch(64, 310, "f-cell", "finished values")
    f.swatch(232, 310, "f-cell mask", "one GPU's part of a sum")
    f.swatch(470, 310, "f-cell hot", "crossing between the GPUs")
    return f


CAPTIONS = [
    "Each GPU holds its own two tokens, fresh from layer norm.",
    "All-gather: each GPU sends its two tokens to the other.",
    "Both GPUs hold all four tokens, as the split layers need.",
    "Column-split: each GPU computes its half of the hidden numbers.",
    "Row-split: each GPU holds a full-size part of the sum.",
    "Reduce-scatter: each GPU sends away the two rows it will not keep.",
    "Each GPU holds two finished tokens again, ready for dropout.",
]


# What the build collects


def train(result) -> dict:
    return {g: result("a100", CH, f"04_train_step_g{g}") for g in COUNTS}


def figures(result) -> dict:
    runs = train(result)
    split_counts = [g for g in COUNTS if g > 1]
    labels = [str(g) for g in COUNTS]
    acts = charts.line_chart(
        "Activations one GPU keeps after the forward pass", labels,
        [(NAMES[0], [runs[g]["tensor"]["activations_gb"] for g in COUNTS], "a"),
         (NAMES[1], [runs[g]["sequence"]["activations_gb"] for g in COUNTS], "b")],
        "GB kept on one GPU after the forward pass", "GPUs the model is split across",
        end_labels=False)
    legend(acts, NAMES)
    times = charts.line_chart(
        "Time for one training step", labels,
        [(NAMES[0], [runs[g]["tensor"]["step_ms"] for g in COUNTS], "a"),
         (NAMES[1], [runs[g]["sequence"]["step_ms"] for g in COUNTS], "b")],
        "milliseconds for one training step", "GPUs the model is split across",
        end_labels=False)
    legend(times, NAMES)
    panel_flow = flow("One block with sequence parallelism", [
        ("Layer norm", "on this GPU's own tokens"),
        ("Enter: all-gather", "my tokens become all tokens"),
        ("Split layers", "the last one ends in a reduce-scatter"),
        ("Dropout and add", "on this GPU's own tokens again")], loop=(1, 4))
    return {
        "c07_tp_recap": tp_recap(),
        "c07_leftover": leftover(),
        "c07_two_ways": two_ways(),
        "c07_pulled_apart": pulled_apart(),
        "c07_block_flow": panel_flow,
        "c07_block_memory": block_memory(result("a100", CH, "03_trace_shapes_g8")),
        "c07_activations": acts,
        "c07_step_time": times,
        "c07_saving": charts.bar_chart(
            "Share of the activations that sequence parallelism removes",
            [f"{g} GPUs" for g in split_counts],
            [100 * (1 - runs[g]["sequence"]["activations_gb"] / runs[g]["tensor"]["activations_gb"])
             for g in split_counts],
            "per cent of the activations removed", "GPUs the model is split across"),
    }


def animations(result) -> dict:
    return {"c07_block": [(block_frame(i), CAPTIONS[i]) for i in range(len(CAPTIONS))]}


PANELS = {
    "c07_block": ("c07_block_flow", f"{HERE}/tiny_gpt.py", "Block.forward",
                  {1: ["self.norm1(x)", "self.norm2(x)"], 2: ["self.enter(h)"],
                   3: ["self.attention(h)", "self.down("], 4: ["self.drop(h)"]}, "code-wide"),
}

LISTINGS = {
    "c07_doorways": (f"{HERE}/seqpar.py", ("def tensor_parallel()", "return enter, leave")),
    "c07_mirror": (f"{HERE}/seqpar.py", ("class Mirror(", "return ctx.backward_op(grad)")),
    "c07_collectives": (f"{HERE}/seqpar.py", ("def reduce_scatter(x)", "return torch.cat(everyone")),
    "c07_row_linear": (f"{HERE}/seqpar.py", "RowLinear.forward"),
    "c07_shared": (f"{HERE}/seqpar.py", "add_shared_gradients"),
}


def torchrun(g: int, script: str) -> str:
    return f"uv run torchrun --nproc_per_node={g} {HERE}/{script}.py"


OUTPUTS = {
    "c07_two_halves": ("a100", CH, "01_two_halves"),
    "c07_same_g8": ("a100", CH, "02_same_answer_g8", None, torchrun(8, "02_same_answer")),
    "c07_trace_g2": ("a100", CH, "03_trace_shapes_g2", None, torchrun(2, "03_trace_shapes")),
    "c07_train_g8": ("a100", CH, "04_train_step_g8", None, torchrun(8, "04_train_step")),
    "c07_small": ("a100", CH, "05_small_steps"),
}


def variables(result) -> dict:
    runs = train(result)
    halves = result("a100", CH, "01_two_halves")
    same = result("a100", CH, "02_same_answer_g8")
    traces = {g: result("a100", CH, f"03_trace_shapes_g{g}") for g in (2, 8)}
    small = {r["gpus"]: r for r in result("a100", CH, "05_small_steps")["rows"]}
    gaps = [same[m][k] for m in ("tensor", "sequence") for k in ("output", "loss", "gradient")]
    v: dict = {
        "params": f"{runs[8]['parameters'] / 1e9:.2f}", "batch": runs[8]["batch"],
        "tokens": runs[8]["tokens"], "width": f"{runs[8]['width']:,}", "layers": runs[8]["layers"],
        "tiny_all_reduce": halves["sent"]["all-reduce"],
        "tiny_half": halves["sent"]["reduce-scatter"],
        "same_gap": f"{max(gaps):.1e}",
        "same_tokens": same["tensor"]["held"][1], "same_share": same["sequence"]["held"][1],
    }
    # Tensor parallelism alone: one part of the activations divides by G and one part does not.
    one, eight = (runs[g]["tensor"]["activations_gb"] for g in (1, 8))
    floor = (8 * eight - one) / 7
    bandwidth = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]
    v |= {"eighth": f"{one / 8:.1f}", "floor": f"{floor:.1f}",
          "above_floor": ", ".join(f"{runs[g]['tensor']['activations_gb'] - floor:.1f}"
                                   for g in COUNTS)}
    for g, run in runs.items():
        a, b = run["tensor"], run["sequence"]
        saved = small[1]["ms"] - small[g]["ms"]  # work the small steps no longer do
        extra = b["collective_ms"] - a["collective_ms"]  # added time inside collectives
        v[f"g{g}"] = {
            "tp_act": f"{a['activations_gb']:.1f}", "sp_act": f"{b['activations_gb']:.1f}",
            "saved_pct": f"{abs(100 * (1 - b['activations_gb'] / a['activations_gb'])):.0f}",
            "tp_ms": f"{a['step_ms']:.0f}", "sp_ms": f"{b['step_ms']:.0f}",
            "tp_coll_ms": f"{a['collective_ms']:.0f}", "sp_coll_ms": f"{b['collective_ms']:.0f}",
            "tp_calls": a["collectives"], "sp_calls": b["collectives"],
            "tp_sent": f"{a['sent_blocks_gb']:.2f}", "sp_sent": f"{b['sent_blocks_gb']:.2f}",
            "sp_shared_mb": f"{b['sent_shared_gb'] * 1024:.0f}",
            "ideal_ms": f"{a['sent_blocks_gb'] / bandwidth * 1000:.0f}",
            "speedup": f"{runs[1]['tensor']['step_ms'] / a['step_ms']:.1f}",
            "faster": "faster" if b["step_ms"] < a["step_ms"] else "slower",
            "ms_gap": f"{abs(b['step_ms'] - a['step_ms']):.0f}",
            "small_full": f"{small[1]['ms']:.0f}", "small_share": f"{small[g]['ms']:.0f}",
            "small_saved": f"{saved:.0f}", "coll_extra": f"{extra:.0f}",
            "expected": f"{saved - extra:.0f}",
        }
    for g, t in traces.items():
        full, shard = t["tensor"][0], t["sequence"][0]
        v[f"t{g}"] = {
            "full_shape": str(tuple(full["shape"])), "shard_shape": str(tuple(shard["shape"])),
            "full_mb": f"{full['mb']:.0f}", "shard_mb": f"{shard['mb']:.0f}",
            "total_tp": f"{t['total_tensor']:,.0f}", "total_sp": f"{t['total_sequence']:,.0f}",
            "weights_shape": str(tuple(next(r for r in t["tensor"]
                                            if r["tensor"] == "attention weights")["shape"])),
        }
    return {"c07": v}
