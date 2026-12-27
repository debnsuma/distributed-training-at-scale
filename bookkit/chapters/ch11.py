"""Chapter 11, trading time for memory: figures, animations, panels and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "11-trading-time-for-memory"
GB = 2**30
RUN = f"uv run python code/{CH}/"


def gb(v: float, digits: int = 1) -> str:
    return f"{v / GB:.{digits}f}"


def letters(f: Fig, x: float, y: float, dims: str, anchor: str = "start") -> None:
    """A shape such as (B, S, D) with every letter in its own colour, starting at x."""
    step, pad = 20, 6
    width = pad * 2 + step * len(dims) - 8
    if anchor == "middle":
        x -= width / 2
    f.text(x, y, "(", "f-lbl small mute")
    for i, d in enumerate(dims):
        f.text(x + pad + i * step, y, d, f"f-dim d{d}")
        if i < len(dims) - 1:
            f.text(x + pad + i * step + 11, y, ",", "f-lbl small mute")
    f.text(x + pad + step * len(dims) - 8, y, ")", "f-lbl small mute")


def outline(f: Fig, x, y, w, h) -> None:
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.2"/>')


# What the forward pass keeps, to scale -------------------------------------------------

def per_block(step: dict) -> tuple[float, float]:
    """Bytes of working tensors one block keeps in a plain step, and bytes of one checkpoint."""
    rows = {r["name"]: r for r in step["rows"]}
    checkpoint = step["checkpoint"]
    kept = (rows["plain"]["after_forward"] - rows["by hand"]["after_forward"]) / step["layers"]
    return kept + checkpoint, checkpoint


def kept_picture(step: dict) -> Fig:
    """Plain step against recomputation: what sits in memory when the forward pass ends."""
    L = step["layers"]
    block, checkpoint = per_block(step)
    full = 250  # drawn width of one block's working tensors
    small = full * checkpoint / block
    row, y0 = 10, 78
    f = Fig(720, y0 + L * row + 78, "What the forward pass keeps, with and without recomputation")
    xa, xb = 56, 420
    f.tag(xa, 14, "plain step")
    f.tag(xb, 14, "with recomputation")
    f.text(xa, 56, "every block keeps its working tensors", "f-lbl small mute")
    f.text(xb, 56, "every block keeps only its input", "f-lbl small mute")
    for i in range(L):
        y = y0 + i * row
        f.rect(xa, y, full, row - 2, "f-cell")
        outline(f, xa, y, full, row - 2)
        f.rect(xb, y, small, row - 2, "f-cell hot")
        outline(f, xb, y, small, row - 2)
    # the one block being rebuilt during the backward pass
    f.rect(xb + small + 6, y0, full, row - 2, "f-cell")
    outline(f, xb + small + 6, y0, full, row - 2)
    f.text(xb + small + 12, y0 + 26, "one block rebuilt at a time,", "f-lbl small mute")
    f.text(xb + small + 12, y0 + 43, "during the backward pass", "f-lbl small mute")
    for x in (xa, xb):
        f.line(x - 14, y0, x - 14, y0 + L * row - 2, "f-edge eL")
        f.text(x - 22, y0 + L * row / 2 + 5, "L", "f-dim dL", "end")
    yb = y0 + L * row + 20
    f.text(xa, yb, f"{L} blocks * {block / GB:.2f} GB = {L * block / GB:.1f} GB", "f-lbl")
    f.text(xb, yb, f"{L} checkpoints * {checkpoint / 2**20:.0f} MB = {L * checkpoint / GB:.1f} GB",
           "f-lbl")
    f.text(xb, yb + 20, f"and one block of {block / GB:.2f} GB", "f-lbl")
    f.rect(xb, yb + 34, small, row - 2, "f-cell hot")
    outline(f, xb, yb + 34, small, row - 2)
    f.text(xb + small + 8, yb + 43, "a checkpoint:", "f-lbl small")
    letters(f, xb + small + 96, yb + 43, "BSD")
    f.text(xa, yb + 43, "drawn to scale: bar length is memory", "f-lbl small mute")
    return f


# The backward pass with recomputation, one frame per event ---------------------------------

def backward_frame(k: int) -> Fig:
    """Frame k of the walk through four blocks. 0: forward done. 1: output layer.
    Then two frames per block, last block first: rebuilt, then used and released."""
    n = 4
    f = Fig(720, 330, "The backward pass with recomputation, block by block")
    rebuilt = None  # the block whose working tensors exist in this frame
    done = 0  # how many blocks have their gradients
    if k >= 2:
        done = (k - 2) // 2 + (k - 2) % 2
        if (k - 2) % 2 == 0:
            rebuilt = n - (k - 2) // 2
    xb, xc, xw, xg = 24, 170, 206, 520
    f.text(xb, 24, "the model", "f-lbl small mute")
    f.text(xc - 8, 24, "kept", "f-lbl small mute")
    f.text(xw, 24, "working tensors, rebuilt", "f-lbl small mute")
    f.text(xg, 24, "gradients of the weights", "f-lbl small mute")
    f.rect(xb, 38, 120, 34, "f-box dark" if k == 1 else "f-box soft")
    f.text(xb + 60, 60, "output and loss", "f-lbl small inv" if k == 1 else "f-lbl small", "middle")
    if k == 1:
        f.text(xw, 60, "ordinary backward: the gradient of block 4's output", "f-lbl small")
    for b in range(n, 0, -1):
        y = 38 + (n - b + 1) * 52
        f.rect(xb, y, 120, 34, "f-box")
        f.text(xb + 60, y + 22, f"block {b}", "f-lbl", "middle")
        gone = b > n - done  # its checkpoint has been used and released
        f.rect(xc, y + 5, 14, 24, "f-chip ghost" if gone else "f-cell cached")
        if not gone:
            outline(f, xc, y + 5, 14, 24)
        if b == rebuilt:
            f.rect(xw, y + 5, 290, 24, "f-cell hot")
            outline(f, xw, y + 5, 290, 24)
            f.wire([(xc + 16, y + 17), (xw - 2, y + 17)])
        else:
            f.rect(xw, y + 5, 290, 24, "f-chip ghost")
        f.rect(xg, y + 3, 170, 28, "f-box dark" if gone else "f-chip ghost")
        f.text(xg + 85, y + 22, "ready" if gone else "not yet",
               "f-lbl small inv" if gone else "f-lbl small mute", "middle")
    held = n - done
    f.text(xb, 314, f"held now: {held} checkpoint{'s' if held != 1 else ''}, "
           f"{'one block of' if rebuilt else 'no'} working tensors, "
           f"gradients for {done} of {n} blocks",
           "f-lbl small")
    return f


BACKWARD_CAPTIONS = [
    "Forward, with nothing recorded. Each block's working tensors are freed at once; only the "
    "four inputs are kept.",
    "The output layer runs the ordinary way and hands back the gradient of block 4's output.",
] + [text for b in (4, 3, 2, 1) for text in (
    f"Block {b} runs forward a second time from its checkpoint. This time its working tensors "
    "are kept.",
    f"Backward through block {b}: its weights have their gradients. The working tensors and "
    "the checkpoint are released.")]


# Accumulation, one frame per microbatch ---------------------------------------------------

def accumulate_frame(k: int) -> Fig:
    """Frame k: 0 before anything, 1 to 4 after that microbatch, 5 after the optimizer step."""
    n, per = 4, 2
    f = Fig(720, 300, "Gradient accumulation over four microbatches")
    x0, y0, row = 24, 60, 22
    f.text(x0, 30, "one batch of 8 sequences", "f-lbl small mute")
    for i in range(n * per):
        current = 1 <= k <= n and i // per == k - 1
        used = i // per < k - 1 or k == n + 1
        cls = "f-cell hot" if current else "f-cell mask" if used else "f-cell"
        f.rect(x0, y0 + i * row, 130, row - 4, cls)
        outline(f, x0, y0 + i * row, 130, row - 4)
    xm = 230
    f.text(xm, 30, "activations in memory", "f-lbl small mute")
    f.rect(xm, y0, 150, n * per * row - 4, "f-chip ghost")
    f.text(xm + 75, y0 + n * per * row + 14, "the whole batch would need this", "f-lbl small mute",
           "middle")
    if 1 <= k <= n:
        f.rect(xm, y0, 150, per * row - 4, "f-cell hot")
        outline(f, xm, y0, 150, per * row - 4)
        f.wire([(x0 + 132, y0 + (k - 1) * per * row + row - 2), (xm - 2, y0 + row - 2)])
        f.wire([(xm + 152, y0 + row - 2), (458, y0 + row - 2)])
    xg = 460
    f.text(xg, 30, "gradients, added in place", "f-lbl small mute")
    filled = 0 if k == n + 1 else k
    for i in range(n):
        f.rect(xg + i * 44, y0, 44, 44, "f-cell cached" if i < filled else "f-cell")
        outline(f, xg + i * 44, y0, 44, 44)
        f.text(xg + i * 44 + 22, y0 + 27, "1/4" if i < filled else "", "f-tick strong", "middle")
    f.text(xg, y0 + 64, f"sum so far: {filled} of {n} microbatches", "f-lbl small")
    f.rect(xg, y0 + 96, 176, 44, "f-box dark" if k == n + 1 else "f-box soft")
    f.text(xg + 88, y0 + 123, "optimizer step", "f-lbl inv" if k == n + 1 else "f-lbl mute",
           "middle")
    if k == n + 1:
        f.text(xg, y0 + 160, "one update, from all 8 sequences", "f-lbl small")
    return f


ACCUMULATE_CAPTIONS = [
    "A batch of 8 sequences is wanted, but only 2 fit in memory at a time.",
    "Microbatch 1 goes forward and backward. Its gradient, divided by 4, is left in place.",
    "Microbatch 2: its activations reuse the same memory. Its gradient is added to the first.",
    "Microbatch 3: the weights have not changed, so the gradients can simply be added.",
    "Microbatch 4: the sum is now the gradient of the mean loss over all 8 sequences.",
    "The optimizer steps once and the gradients are cleared, exactly as after one large batch.",
]


# Charts ------------------------------------------------------------------------------------

def time_bars(step: dict) -> Fig:
    """Step time to scale: a plain step, and the same step plus one more forward pass."""
    rows = {r["name"]: r for r in step["rows"]}
    plain, hand, forward = rows["plain"]["ms"], rows["by hand"]["ms"], step["forward_ms"]
    f = Fig(720, 214, "Time of a step with and without recomputation, to scale")
    x0, scale = 232, 430 / hand
    entries = [("one forward pass, nothing kept", [(forward, "f-cell hot")], forward),
               ("plain step", [(plain, "f-cell")], plain),
               ("step with recomputation", [(plain, "f-cell"), (hand - plain, "f-cell hot")], hand)]
    for i, (name, parts, total) in enumerate(entries):
        y = 26 + i * 56
        f.text(x0 - 12, y + 21, name, "f-lbl small", "end")
        x = x0
        for value, cls in parts:
            f.rect(x, y, value * scale, 32, cls)
            outline(f, x, y, value * scale, 32)
            x += value * scale
        f.text(x + 8, y + 21, f"{total:.0f} ms", "f-tick strong")
    f.text(x0, 202, "the marigold piece is the extra work: one forward pass, run a second time",
           "f-lbl small mute")
    return f


def two_lines(label: str, rows: list, key: str, xlabel: str, unit: str,
              card: float | None = None) -> Fig:
    """Peak memory of the plain and the recomputed step. A plain step that did not fit is
    marked, and `card` draws the memory of the GPU as a line across the top."""
    top = max(r[k]["peak"] for r in rows for k in ("plain", "recompute") if r[k]) / GB
    ymax = charts.nice_max(card or top)
    f, (x0, x1, y0, y1) = charts._frame(label, "GB at the highest point of a step", xlabel, ymax)
    xs = [x0 + 30 + i * (x1 - x0 - 60) / (len(rows) - 1) for i in range(len(rows))]
    yc = y0 - (y0 - y1) * (card or 0) / ymax
    if card:
        f.line(x0, yc, x1, yc, "f-axis")
        f.text(x1 - 4, yc + 16, f"this GPU holds {card:.0f} GB", "f-tick strong", "end")
    for x, r in zip(xs, rows, strict=True):
        f.text(x, y0 + 18, str(r[key]), "f-tick", "middle")
    for kind, cls, name in (("plain", "a", "plain"), ("recompute", "b", "recomputation")):
        pts = [(x, y0 - (y0 - y1) * r[kind]["peak"] / GB / ymax)
               for x, r in zip(xs, rows, strict=True) if r[kind]]
        f.o.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                   + f'" class="f-series {cls}"/>')
        for x, y in pts:
            f.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f-dot {cls}"/>')
        last = [r for r in rows if r[kind]][-1][kind]["peak"] / GB
        ly = y1 + (24 if cls == "a" else 44)  # a legend, top left, clear of both lines
        f.o.append(f'<polyline points="{x0 + 12},{ly - 4} {x0 + 40},{ly - 4}" '
                   f'class="f-series {cls}"/>')
        f.text(x0 + 48, ly, f"{name}: {last:.1f} GB at {rows[len(pts) - 1][key]} {unit}",
               "f-tick strong")
    for r in rows:
        if r["plain"] is None:
            f.text(x1 - 4, yc + 33, "plain step at " + str(r[key]) + ":", "f-tick strong", "end")
            f.text(x1 - 4, yc + 48, "out of memory", "f-tick strong", "end")
    return f


def figures(result) -> dict:
    step = result("a100", CH, "02_recompute_step")
    seg = result("a100", CH, "03_segment_size")
    sweep = result("a100", CH, "04_depth_and_length")
    acc = result("a100", CH, "06_accumulate")
    rows = {r["name"]: r for r in step["rows"]}
    return {
        "c11_kept": kept_picture(step),
        "c11_flow": flow("One step with recomputation", [
            ("Forward, nothing recorded", "working tensors are freed at once"),
            ("Keep each segment's input", "one checkpoint per segment"),
            ("Output layer, as usual", "gives the first gradient"),
            ("Rebuild one segment", "its second forward pass"),
            ("Backward through it", "then release it")], loop=(4, 5)),
        "c11_peak": charts.bar_chart(
            "Highest memory in one step, three ways", ["plain", "by hand", "library"],
            [rows[n]["peak"] / GB for n in ("plain", "by hand", "library")],
            "GB at the highest point", "how the step is run", fmt="{:.1f}"),
        "c11_time": time_bars(step),
        "c11_segments": charts.bar_chart(
            "Peak memory against the size of a segment", [str(r["size"]) for r in seg["rows"]],
            [r["peak"] / GB for r in seg["rows"]], "GB at the highest point",
            "blocks covered by one checkpoint", fmt="{:.1f}"),
        "c11_depth": two_lines("Peak memory as the model gets deeper", sweep["depth"],
                               "layers", "layers", "layers"),
        "c11_length": two_lines("Peak memory as sequences get longer", sweep["length"],
                                "tokens", "tokens per sequence", "tokens",
                                sweep["memory"] / GB),
        "c11_micro": charts.bar_chart(
            "Peak memory against the size of a microbatch",
            [f"{r['pieces']} * {r['micro']}" for r in acc["rows"]],
            [r["peak"] / GB for r in acc["rows"]], "GB at the highest point",
            "microbatches * sequences in each", fmt="{:.1f}"),
    }


def animations(result) -> dict:
    return {
        "c11_backward": [(backward_frame(k), BACKWARD_CAPTIONS[k]) for k in range(10)],
        "c11_accumulate": [(accumulate_frame(k), ACCUMULATE_CAPTIONS[k]) for k in range(6)],
    }


PANELS = {
    "c11_step": ("c11_flow", f"code/{CH}/recompute.py",
                 ("def forward_keeping_checkpoints", "return loss"),
                 {1: ["# Nothing is recorded", "# working tensors are freed", "torch.no_grad()", "x = model.embed(ids)",
                      "x = run(segment, x)"],
                  2: ["checkpoints.append(x)"],
                  3: ["# The output layer", "x.requires_grad_()", "loss = loss_of", "loss.backward()",
                      "grad = x.grad  # from the loss"],
                  4: ["# Take this segment", "# and run the segment", "checkpoints.pop()",
                      "out = run(segment, x)"],
                  5: ["# Gradients for its", "# its input: the segment", "out.backward(grad)",
                      "grad = x.grad  # passed down"]},
                 "code-wide"),
}

LISTINGS = {
    "c11_tiny": (f"code/{CH}/01_tiny_example.py", ("checkpoints = []", "grad = x.grad")),
    "c11_library": (f"code/{CH}/02_recompute_step.py", "library"),
    "c11_selective": (f"code/{CH}/05_selective.py", "step"),
    "c11_accumulated": (f"code/{CH}/06_accumulate.py", "accumulated_backward"),
    "c11_scaled": (f"code/{CH}/08_loss_scaling.py", "gradients"),
}

OUTPUTS = {
    "c11_tiny": ("a100", CH, "01_tiny_example"),
    "c11_step": ("a100", CH, "02_recompute_step"),
    "c11_step_spark": ("spark", CH, "02_recompute_step", ("one forward", "library |")),
    "c11_segments": ("a100", CH, "03_segment_size"),
    "c11_sweep": ("a100", CH, "04_depth_and_length"),
    "c11_selective": ("a100", CH, "05_selective"),
    "c11_accumulate": ("a100", CH, "06_accumulate"),
    "c11_differs": ("a100", CH, "07_when_it_differs"),
    "c11_scaling": ("a100", CH, "08_loss_scaling"),
}


def variables(result) -> dict:
    tiny = result("a100", CH, "01_tiny_example")
    step = result("a100", CH, "02_recompute_step")
    spark = result("spark", CH, "02_recompute_step")
    seg = result("a100", CH, "03_segment_size")
    sweep = result("a100", CH, "04_depth_and_length")
    sel = result("a100", CH, "05_selective")
    acc = result("a100", CH, "06_accumulate")
    differs = result("a100", CH, "07_when_it_differs")
    scaling = result("a100", CH, "08_loss_scaling")

    rows = {r["name"]: r for r in step["rows"]}
    plain, hand, lib = rows["plain"], rows["by hand"], rows["library"]
    block, checkpoint = per_block(step)
    L = step["layers"]
    v = {
        "batch": step["batch"], "tokens": f"{step['tokens']:,}", "layers": L,
        "floor": gb(step["floor"]), "forward_ms": f"{step['forward_ms']:.0f}",
        "plain_after": gb(plain["after_forward"]), "plain_peak": gb(plain["peak"]),
        "plain_ms": f"{plain['ms']:.0f}",
        "hand_after": gb(hand["after_forward"]), "hand_peak": gb(hand["peak"]),
        "hand_ms": f"{hand['ms']:.0f}",
        "lib_peak": gb(lib["peak"]), "lib_ms": f"{lib['ms']:.0f}",
        "saved": gb(plain["peak"] - hand["peak"]),
        "saved_pct": f"{100 * (plain['peak'] - hand['peak']) / plain['peak']:.0f}",
        "extra_ms": f"{hand['ms'] - plain['ms']:.0f}",
        "extra_pct": f"{100 * (hand['ms'] / plain['ms'] - 1):.0f}",
        "lib_extra_pct": f"{100 * (lib['ms'] / plain['ms'] - 1):.0f}",
        "plain_act": gb(plain["after_forward"] - step["floor"]),
        "hand_act": gb(hand["after_forward"] - step["floor"], 2),
        "above_floor": gb(hand["peak"] - step["floor"]),
        "block_gb": gb(block, 2), "checkpoint_mb": f"{checkpoint / 2**20:.0f}",
        "ratio": f"{block / checkpoint:.0f}",
        "diff_hand": f"{step['differences']['by hand']:.1e}",
        "diff_lib": f"{step['differences']['library']:.1e}",
        "largest": f"{step['largest_gradient']:.2f}",
        "backward_over_forward": f"{(plain['ms'] - step['forward_ms']) / step['forward_ms']:.1f}",
    }
    srows = {r["name"]: r for r in spark["rows"]}
    v["spark"] = {
        "plain_peak": gb(srows["plain"]["peak"]), "hand_peak": gb(srows["by hand"]["peak"]),
        "plain_ms": f"{srows['plain']['ms']:.0f}", "hand_ms": f"{srows['by hand']['ms']:.0f}",
        "extra_pct": f"{100 * (srows['by hand']['ms'] / srows['plain']['ms'] - 1):.0f}",
    }
    v["tiny"] = {f"h{r['size']}": r["held"] for r in tiny["rows"]} | {"layers": tiny["layers"]}
    by_size = {r["size"]: r for r in seg["rows"]}
    v["seg"] = {f"s{s}": {"peak": gb(r["peak"]), "ms": f"{r['ms']:.0f}",
                          "checkpoints": r["checkpoints"]} for s, r in by_size.items()}
    v["seg"]["per_block"] = gb((by_size[22]["peak"] - by_size[1]["peak"]) / 21, 2)
    times = [r["ms"] for r in seg["rows"]]
    v["seg"]["spread_ms"] = f"{max(times) - min(times):.0f}"
    depth = sweep["depth"]
    v["depth"] = {f"d{r['layers']}": {"plain": gb(r["plain"]["peak"]),
                                      "recompute": gb(r["recompute"]["peak"]),
                                      "plain_ms": f"{r['plain']['ms']:.0f}",
                                      "recompute_ms": f"{r['recompute']['ms']:.0f}"}
                  for r in depth}
    span = depth[-1]["layers"] - depth[0]["layers"]
    v["depth"]["plain_per_layer"] = gb((depth[-1]["plain"]["peak"] - depth[0]["plain"]["peak"])
                                       / span, 2)
    v["depth"]["recompute_per_layer"] = gb(
        (depth[-1]["recompute"]["peak"] - depth[0]["recompute"]["peak"]) / span, 2)
    per_layer = 4 * 2048 * 2048 + 3 * 2048 * 5504 + 2 * 2048  # parameters of one block
    v["depth"]["state_per_layer"] = gb(16 * per_layer, 2)
    v["depth"]["layer_millions"] = f"{per_layer / 1e6:.0f}"
    if sweep["length"][-1]["plain"] is not None:
        raise SystemExit("chapter 11: the plain step at the longest sequence fitted in memory; "
                         "the text says it does not. Raise the last entry of LENGTHS.")
    v["length"] = {}
    for r in sweep["length"]:
        entry = {"recompute": gb(r["recompute"]["peak"]),
                 "recompute_ms": f"{r['recompute']['ms']:,.0f}",
                 "recompute_s": f"{r['recompute']['ms'] / 1000:.1f}"}
        if r["plain"]:
            entry |= {"plain": gb(r["plain"]["peak"]), "plain_ms": f"{r['plain']['ms']:,.0f}",
                      "extra_pct": f"{100 * (r['recompute']['ms'] / r['plain']['ms'] - 1):.0f}"}
        else:
            entry |= {"plain": "out of memory"}
        v["length"][f"t{r['tokens']}"] = entry
    v["length"]["last"] = dict(entry)
    v["length"]["last_tokens"] = f"{sweep['length'][-1]['tokens']:,}"
    v["length"]["times_base"] = f"{sweep['length'][-1]['tokens'] / 1024:g}"
    v["length"]["card"] = gb(sweep["memory"])
    first, last = sweep["length"][0], sweep["length"][-1]
    v["length"]["recompute_growth"] = gb(last["recompute"]["peak"] - first["recompute"]["peak"])
    v["length"]["times_longer"] = f"{last['tokens'] // first['tokens']}"
    for kind in ("fused", "stored"):
        base = sel[kind][0]
        v[kind] = {r["name"].split()[0].replace("-", "_"): {
            "peak": gb(r["peak"]), "ms": f"{r['ms']:.0f}",
            "saved": gb(base["peak"] - r["peak"]), "extra": f"{r['ms'] - base['ms']:.0f}",
            "rate": f"{(base['peak'] - r['peak']) / 2**20 / (r['ms'] - base['ms']):.0f}"
            if r is not base else "",
        } for r in sel[kind]}
    v["stored"]["table"] = gb(sel["stored"][0]["peak"] - sel["fused"][0]["peak"])
    v["stored"]["one_table_mb"] = f"{step['batch'] * 16 * step['tokens'] ** 2 * 4 / 2**20:.0f}"
    arows = {r["micro"]: r for r in acc["rows"]}
    v["acc"] = {f"m{m}": {"peak": gb(r["peak"]), "ms": f"{r['ms']:,.0f}", "pieces": r["pieces"],
                          "diff": f"{100 * r['difference'] / acc['largest_gradient']:.4f}"}
                for m, r in arows.items()}
    v["acc"] |= {
        "batch": acc["batch"],
        "over_plain4": gb(arows[4]["peak"] - plain["peak"]),
        "saved": gb(arows[8]["peak"] - arows[1]["peak"]),
        "slower_pct": f"{100 * (arows[1]['ms'] / arows[8]['ms'] - 1):.0f}",
        "worst_diff": f"{100 * max(r['difference'] for r in acc['rows']) / acc['largest_gradient']:.4f}",
    }
    v["differs"] = {k: f"{val:.0f}" if val >= 1 else f"{val:g}" for k, val in differs.items()}
    srow = {r["name"]: r for r in scaling["rows"]}
    v["scaling"] = {
        "fp16_lost": f"{100 * srow['fp16']['lost']:.3f}",
        "fp16_untrained": f"{100 * srow['fp16']['untrained']:.0f}",
        "fp16_error": f"{100 * srow['fp16']['error']:.1f}",
        "scaled_untrained": f"{100 * srow['fp16 with the loss scaled']['untrained']:.0f}",
        "scaled_error": f"{100 * srow['fp16 with the loss scaled']['error']:.2f}",
        "bf16_untrained": f"{100 * srow['bf16']['untrained']:.0f}",
        "bf16_error": f"{100 * srow['bf16']['error']:.1f}",
        "tokens": f"{scaling['tokens']:,}", "vocab": f"{scaling['vocab']:,}",
        "scores_millions": f"{scaling['tokens'] * scaling['vocab'] / 1e6:.0f}",
    }
    return {"c11": v}
