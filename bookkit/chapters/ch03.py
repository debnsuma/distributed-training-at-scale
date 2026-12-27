"""Chapter 3, collectives: figures, the ring animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "03-collectives"
CW, CELL_H, GAP, X0 = 42, 24, 18, 78  # one number's cell, the gap between GPUs, the left margin
GB = 2**30


# Drawing helpers shared by the figures of this chapter.

def _slots(values: list, r: int, G: int) -> list:
    """Where a GPU's numbers sit among its G slots. A single number sits in slot r."""
    if len(values) == G:
        return list(values)
    out = [None] * G
    if len(values) == 1:
        out[r] = values[0]
    return out


def _strip(f: Fig, x: float, y: float, slots: list, hot=(), soft=(), cw=CW, h=CELL_H):
    """One GPU's numbers as a row of cells. Empty slots are dashed outlines."""
    for s, v in enumerate(slots):
        if v is None:
            f.rect(x + s * cw + 2, y + 2, cw - 4, h - 4, "f-chip ghost")
            continue
        cls = "f-cell hot" if s in hot else "f-cell cached" if s in soft else "f-cell"
        f.rect(x + s * cw, y, cw, h, cls)
        f.rect(x + s * cw, y, cw, h, "f-wire")
        f.text(x + s * cw + cw / 2, y + h / 2 + 4, v, "f-tick strong", "middle")


def _gpu_x(r: int, G: int) -> float:
    return X0 + r * (G * CW + GAP)


def _width(G: int) -> float:
    return _gpu_x(G - 1, G) + G * CW + 14


def _row(f: Fig, y: float, table: list, G: int, label: str, previous: list | None = None):
    """Every GPU's strip on one line. Cells that differ from `previous` arrived over the network."""
    f.text(X0 - 12, y + CELL_H / 2 + 4, label, "f-tick", "end")
    now = [_slots(vals, r, G) for r, vals in enumerate(table)]
    was = [_slots(vals, r, G) for r, vals in enumerate(previous)] if previous else now
    for r in range(G):
        hot = {s for s in range(G) if now[r][s] is not None and now[r][s] != was[r][s]}
        _strip(f, _gpu_x(r, G), y, now[r], hot)
    return now


def _legend(fig: Fig, entries: list, x: float = 92, y: float = 66) -> Fig:
    """Name the lines of a chart in a corner that the lines leave empty, between grid lines."""
    for i, (name, cls) in enumerate(entries):
        yy = y + 20 * i
        fig.o.append(f'<polyline points="{x:g},{yy:g} {x + 26:g},{yy:g}" class="f-series {cls}"/>')
        fig.o.append(f'<circle cx="{x + 13:g}" cy="{yy:g}" r="4" class="f-dot {cls}"/>')
        fig.text(x + 36, yy + 4, name, "f-tick strong")
    return fig


def _heads(f: Fig, y: float, G: int):
    for r in range(G):
        f.text(_gpu_x(r, G) + G * CW / 2, y, f"GPU {r}", "f-lbl small", "middle")


def _down(f: Fig, y0: float, y1: float, G: int):
    for r in range(G):
        x = _gpu_x(r, G) + G * CW / 2
        f.wire([(x, y0), (x, y1)])


def before_after(rows: list, G: int, label: str) -> Fig:
    """A run of collectives, each as the numbers on every GPU before and after."""
    band = 128
    f = Fig(_width(G), 30 + band * len(rows), label)
    _heads(f, 18, G)
    for i, row in enumerate(rows):
        y = 34 + i * band
        f.tag(X0, y, row["name"])
        f.text(X0 + 7.6 * len(row["name"]) + 24, y + 13, row["what"], "f-lbl small mute")
        _row(f, y + 28, row["before"], G, "before")
        _down(f, y + 28 + CELL_H + 3, y + 28 + CELL_H + 19, G)
        _row(f, y + 28 + CELL_H + 22, row["after"], G, "after", row["before"])
    return f


def identity(states: dict, G: int) -> Fig:
    """All-reduce as two collectives in a row, with the state in between."""
    f = Fig(_width(G) + 124, 262, "All-reduce is reduce-scatter followed by all-gather")
    _heads(f, 18, G)
    ys = [30, 116, 202]
    _row(f, ys[0], states["start"], G, "start")
    _row(f, ys[1], states["after reduce-scatter"], G, "between", [[] for _ in range(G)])
    _row(f, ys[2], states["after all-gather"], G, "end", states["after reduce-scatter"])
    for (a, b), name in zip(((ys[0], ys[1]), (ys[1], ys[2])), ("reduce-scatter", "all-gather"),
                            strict=True):
        _down(f, a + CELL_H + 4, b - 5, G)
        # The name of the step sits left of the first arrow, so it never covers one.
        f.tag(X0 + G * CW / 2 - 12, (a + CELL_H + b) / 2 - 9, name, "end")
    right = _width(G) + 2
    f.o.append(f'<path d="M{right:g},{ys[0]} H{right + 12:g} V{ys[2] + CELL_H} H{right:g}" '
               'class="f-wire"/>')
    f.tag(right + 22, (ys[0] + ys[2] + CELL_H) / 2 - 9, "all-reduce")
    return f


def root_or_ring(G: int, root_sends: float, ring_sends: float) -> Fig:
    """The two wirings for an all-reduce built by hand, with the data on each link to scale."""
    f = Fig(760, 330, "An all-reduce through one GPU, and an all-reduce round a ring")
    bw, bh, c = 76, 40, 13  # GPU box, and one piece of a tensor drawn as a square

    def gpu(x, y, r):
        f.rect(x, y, bw, bh, "f-box dark")
        f.text(x + bw / 2, y + bh / 2 + 5, f"GPU {r}", "f-lbl inv", "middle")

    def tensor(x, y, pieces):
        for k in range(pieces):
            f.rect(x + k * c, y, c, c, "f-cell hot")
            f.rect(x + k * c, y, c, c, "f-wire")

    # Left: everything goes through GPU 0.
    f.tag(20, 8, "through one GPU")
    f.rect(30, 50, bw, 220, "f-box dark")  # GPU 0 is drawn tall: every link ends on it
    f.text(30 + bw / 2, 165, "GPU 0", "f-lbl inv", "middle")
    for k in range(1, 4):
        y = 50 + (k - 1) * 90
        gpu(270, y, k)
        f.wire([(269, y + 12), (107, y + 12)])  # the tensor on its way in
        f.wire([(106, y + 28), (269, y + 28)])  # the sum on its way back
        tensor(162, y - 5, 4)
        tensor(162, y + 32, 4)
    f.text(30, 306, f"GPU 0 receives {G - 1} whole tensors and sends {root_sends:.0f}",
           "f-lbl small")

    # Right: a ring. Each link carries one piece at a time.
    f.line(380, 20, 380, 314, "f-rule")
    f.tag(410, 8, "round a ring")
    corners = [(430, 50), (640, 50), (640, 230), (430, 230)]
    for r, (x, y) in enumerate(corners):
        gpu(x, y, r)
    f.wire([(506, 70), (639, 70)])
    f.wire([(678, 90), (678, 229)])
    f.wire([(640, 250), (507, 250)])
    f.wire([(468, 230), (468, 91)])
    for x, y in ((566, 50), (688, 153), (566, 258), (446, 153)):
        tensor(x, y, 1)
    f.text(573, 150, "one piece on each", "f-lbl small mute", "middle")
    f.text(573, 168, "link, at each step", "f-lbl small mute", "middle")
    f.text(410, 306, f"every GPU sends {ring_sends:.2f} tensors, to one neighbour", "f-lbl small")
    return f


def tree(G: int) -> Fig:
    """The way up a tree all-reduce: sums meet in pairs, then pairs of pairs."""
    bw, gap, x0, top = 64, 22, 70, 30
    f = Fig(x0 + G * bw + (G - 1) * gap + 16, 196, "A tree all-reduce on its way up")
    left = [x0 + r * (bw + gap) for r in range(G)]
    for r in range(G):
        f.rect(left[r], top, bw, 34, "f-box dark")
        f.text(left[r] + bw / 2, top + 22, f"GPU {r}", "f-lbl inv", "middle")
    d, level = 1, 1
    while d < G:
        y = top + 34 + 30 * level
        slot = bw - 10 - 12 * (level - 1)  # later steps use a slot further left, so no lines cross
        f.text(x0 - 12, y + 4, f"step {level}", "f-tick strong", "end")
        for r in range(d, G, 2 * d):
            a, b = left[r] + slot, left[r - d] + slot
            f.wire([(a, top + 34), (a, y), (b, y), (b, top + 35)])
            f.rect((a + b) / 2 - 16, y - 6, 32, 12, "f-cell hot")
            f.rect((a + b) / 2 - 16, y - 6, 32, 12, "f-wire")
        d, level = 2 * d, level + 1
    f.text(x0, 186, f"Each bar is a whole tensor. After {level - 1} steps GPU 0 holds the total, "
           "and the same steps in reverse hand it back.", "f-lbl small mute")
    return f


# The animation: one frame for the start and one for each step of the ring.

def ring_frame(start: list, steps: list, k: int) -> Fig:
    """Frame k of the ring all-reduce. k = 0 is the start, k >= 1 is the state after step k."""
    G = len(start)
    f = Fig(760, 420, "A ring all-reduce, step by step")
    cw, h = 46, 28
    w = G * cw
    corners = [(66, 70), (760 - 66 - w, 70), (760 - 66 - w, 300), (66, 300)]
    final = steps[-1]["holds"][0]
    now = start if k == 0 else steps[k - 1]["holds"]
    was = start if k <= 1 else steps[k - 2]["holds"]
    for r, (x, y) in enumerate(corners):
        f.tag(x, y - 26, f"GPU {r}")
        landed = {s for s in range(G) if k and now[r][s] != was[r][s]}
        done = {s for s in range(G) if now[r][s] == final[s]}
        _strip(f, x, y, now[r], landed, done, cw, h)
        for s in range(G):
            f.text(x + s * cw + cw / 2, y + h + 15, f"piece {s}" if s == 0 else s, "f-tick",
                   "middle")
    # The ring: 0 to 1 along the top, 1 to 2 down the right, 2 to 3 along the bottom, 3 to 0.
    (x0, y0), (x1, _), (_, y2), _ = corners
    mid = y0 + h / 2
    low = y2 + h / 2
    vx_l, vx_r = x0 + w / 2, x1 + w / 2
    f.wire([(x0 + w + 6, mid), (x1 - 7, mid)])
    f.wire([(vx_r, y0 + h + 24), (vx_r, y2 - 32)])
    f.wire([(x1 - 6, low), (x0 + w + 7, low)])
    f.wire([(vx_l, y2 - 31), (vx_l, y0 + h + 25)])
    if k:
        step = steps[k - 1]
        chips = [((x0 + w + x1) / 2, mid, "above"), (vx_r, (y0 + y2 + h) / 2, "left"),
                 ((x0 + w + x1) / 2, low, "below"), (vx_l, (y0 + y2 + h) / 2, "right")]
        for r, (cx, cy, side) in enumerate(chips):
            piece = step["sent"][r]
            f.rect(cx - 32, cy - 13, 64, 26, "f-chip hot")
            f.text(cx, cy + 4, was[r][piece], "f-tick strong", "middle")
            name = f"piece {piece}"
            if side == "above":
                f.text(cx, cy - 20, name, "f-tick", "middle")
            elif side == "below":
                f.text(cx, cy + 28, name, "f-tick", "middle")
            elif side == "left":
                f.text(cx - 40, cy + 4, name, "f-tick", "end")
            else:
                f.text(cx + 40, cy + 4, name, "f-tick")
        phase = 1 if step["phase"] == "reduce-scatter" else 2
        f.text(380, 172, f"Phase {phase}: {step['phase']}", "f-lbl head", "middle")
        f.text(380, 196, f"step {step['step']} of {G - 1}", "f-lbl mute", "middle")
        f.text(380, 218, "add what arrives" if phase == 1 else "store what arrives",
               "f-lbl small mute", "middle")
    else:
        f.text(380, 184, "Start", "f-lbl head", "middle")
        f.text(380, 208, "nothing has moved yet", "f-lbl mute", "middle")
    f.swatch(66, 402, "f-cell hot", "sent in this step, and where it landed")
    f.swatch(400, 402, "f-cell cached", "a finished piece of the sum")
    return f


def ring_caption(steps: list, k: int, G: int) -> str:
    if k == 0:
        return f"Start: every GPU holds its own {G} numbers, cut into {G} pieces."
    step = steps[k - 1]
    last = step["step"] == G - 1
    if step["phase"] == "reduce-scatter":
        text = (f"Reduce-scatter, step {step['step']} of {G - 1}: every GPU sends one piece to "
                "its right-hand neighbour, which adds it to its own.")
        return text + (" GPU r now holds the finished piece r." if last else "")
    text = (f"All-gather, step {step['step']} of {G - 1}: every GPU passes on the newest "
            "finished piece it holds. The receiver stores it as it is.")
    return text + (" Every GPU now holds the whole sum." if last else "")


# What the build collects.

COUNTS = (2, 4, 8)


def _timing(result, g):
    return result("a100", CH, f"05_collective_timing_g{g}")


def _ways(result, g):
    return {row["way"]: row for row in result("a100", CH, f"04_ring_or_root_g{g}")["rows"]}


def figures(result) -> dict:
    shapes = result("a100", CH, "06_latency_or_bandwidth_g8")
    seven = result("a100", CH, "01_seven_collectives")
    ident = result("a100", CH, "02_identity")
    G = seven["gpus"]
    by_name = {row["name"]: row for row in seven["collectives"]}
    ways = {g: _ways(result, g) for g in COUNTS}
    big = {g: _timing(result, g)["rows"][-1] for g in COUNTS}
    top = _timing(result, max(COUNTS))["rows"]
    link = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]
    return {
        "c03_one_to_all": before_after(
            [by_name[n] for n in ("broadcast", "scatter", "gather", "reduce")], G,
            "Broadcast, scatter, gather and reduce on four GPUs"),
        "c03_all_to_all": before_after(
            [by_name[n] for n in ("all-reduce", "all-gather", "reduce-scatter")], G,
            "All-reduce, all-gather and reduce-scatter on four GPUs"),
        "c03_identity": identity(ident["states"], ident["gpus"]),
        "c03_root_or_ring": root_or_ring(G, ways[G]["through gpu0, by hand"]["busiest_sent"],
                                         ways[G]["ring, by hand"]["busiest_sent"]),
        "c03_ring_flow": flow("One GPU's part in a ring reduce-scatter", [
            ("Cut the tensor into G pieces", "views, nothing is copied"),
            ("Choose two pieces", "one to send, one to add to"),
            ("Swap with both neighbours", "send right, receive from the left"),
            ("Add what arrived", "the running sum grows by one GPU")], loop=(2, 4)),
        "c03_tree": tree(shapes["gpus"]),
        "c03_tree_vs_ring": _legend(charts.line_chart(
            "Time of the tree all-reduce divided by time of the ring",
            list(shapes["sizes"]),
            [("tree divided by ring", [t / r for t, r in zip(shapes["times"]["tree"],
                                                              shapes["times"]["ring"], strict=True)], "a"),
             ("break-even", [1.0] * len(shapes["sizes"]), "b")],
            "tree time / ring time", "size of the tensor", end_labels=False),
            [("tree time divided by ring time", "a"), ("the two are equal", "b")]),
        "c03_root_vs_ring": _legend(charts.line_chart(
            "Two hand-built all-reduces as GPUs are added", [str(g) for g in COUNTS],
            [("through GPU 0", [ways[g]["through gpu0, by hand"]["ms"] for g in COUNTS], "a"),
             ("ring", [ways[g]["ring, by hand"]["ms"] for g in COUNTS], "b")],
            "ms for one all-reduce of 256 MB", "GPUs", fmt="{:.0f}", end_labels=False),
            [(f"through GPU 0: {_ms(ways[max(COUNTS)]['through gpu0, by hand']['ms'])} ms "
              f"on {max(COUNTS)} GPUs", "a"),
             (f"round a ring: {_ms(ways[max(COUNTS)]['ring, by hand']['ms'])} ms", "b")]),
        "c03_three": charts.bar_chart(
            f"The three collectives on a {top[-1]['mb']} MB tensor, {max(COUNTS)} GPUs",
            ["reduce-scatter", "all-gather", "the two together", "all-reduce"],
            [top[-1]["reduce_scatter"], top[-1]["all_gather"],
             top[-1]["reduce_scatter"] + top[-1]["all_gather"], top[-1]["all_reduce"]],
            "ms for one call", "collective", fmt="{:.1f}"),
        "c03_rate": _legend(charts.line_chart(
            "How fast each GPU moves data during an all-reduce",
            [f"{row['mb']} MB" for row in top],
            [(f"{max(COUNTS)} GPUs", [row["rate"] for row in top], "a"),
             ("plain copy", [link] * len(top), "b")],
            "GB per second sent by each GPU", "size of the tensor", unit="GB/s",
            end_labels=False),
            [(f"all-reduce on {max(COUNTS)} GPUs, up to {top[-1]['rate']:.0f} GB/s", "a"),
             (f"a plain copy, {link:.0f} GB/s", "b")], x=280, y=226),
        "c03_gpus": _legend(charts.line_chart(
            "All-reduce of 1 GB: measured, and predicted from the link speed",
            [str(g) for g in COUNTS],
            [("measured", [big[g]["all_reduce"] for g in COUNTS], "a"),
             ("predicted", [big[g]["ring_gb"] / link * 1000 for g in COUNTS], "b")],
            "ms for one all-reduce", "GPUs", end_labels=False),
            [("measured", "a"), ("predicted from the ring formula and the copy speed", "b")],
            y=224),
    }


def animations(result) -> dict:
    ring = result("a100", CH, "03_ring_step_by_step")
    start, steps = ring["start"], ring["steps"]
    return {"c03_ring": [(ring_frame(start, steps, k), ring_caption(steps, k, len(start)))
                         for k in range(len(steps) + 1)]}


def _torchrun(script: str, g: int) -> str:
    return f"uv run torchrun --nproc_per_node={g} code/{CH}/{script}.py"


PANELS = {
    "c03_ring_step": ("c03_ring_flow", f"code/{CH}/collectives.py", "ring_reduce_scatter",
                      {1: ["tensor_split"],
                       2: ["send = ", "keep = ", "neighbour needs", "neighbour passes"],
                       3: ["empty_like(pieces[keep])", "link.swap"],
                       4: ["add_(arriving)"]}, "code-wide"),
}

LISTINGS = {
    "c03_swap": (f"code/{CH}/collectives.py", "Link.swap"),
    "c03_through_root": (f"code/{CH}/collectives.py",
                         ("def reduce(x, root, link)", "return broadcast(x if total is None")),
    "c03_all_gather": (f"code/{CH}/collectives.py", "ring_all_gather"),
    "c03_two_calls": (f"code/{CH}/02_identity.py", "two_calls"),
    "c03_tree": (f"code/{CH}/collectives.py", "tree_all_reduce"),
    "c03_halving": (f"code/{CH}/collectives.py", "halving_doubling_all_reduce"),
    "c03_timed": (f"code/{CH}/05_collective_timing.py", "timed"),
}

OUTPUTS = {
    "c03_one_to_all": ("a100", CH, "01_seven_collectives", ("broadcast:", "3000, 4000] -> -"),
                       _torchrun("01_seven_collectives", 4)),
    "c03_all_to_all": ("a100", CH, "01_seven_collectives", ("all-reduce:", "-> [4444]"),
                       _torchrun("01_seven_collectives", 4)),
    "c03_identity": ("a100", CH, "02_identity", None, _torchrun("02_identity", 4)),
    "c03_ring_trace": ("a100", CH, "03_ring_step_by_step", ("start", "sends piece 3 to gpu0"),
                       _torchrun("03_ring_step_by_step", 4)),
    "c03_ring_check": ("a100", CH, "03_ring_step_by_step", ("numbers on each GPU", "2 * (G - 1)"),
                       _torchrun("03_ring_step_by_step", 4)),
    "c03_ways_g8": ("a100", CH, "04_ring_or_root_g8", None, _torchrun("04_ring_or_root", 8)),
    "c03_timing_g8": ("a100", CH, "05_collective_timing_g8", None,
                      _torchrun("05_collective_timing", 8)),
    "c03_shapes": ("a100", CH, "06_latency_or_bandwidth_g8", None,
                   _torchrun("06_latency_or_bandwidth", 8)),
    "c03_spark": ("spark", CH, "05_collective_timing_g8", None,
                  _torchrun("05_collective_timing", 8)),
}


def _ms(ms: float) -> str:
    """Milliseconds for the text: one decimal below ten, none above."""
    return f"{ms:.1f}" if ms < 10 else f"{ms:.0f}"


def _plain(gap: float) -> str:
    """A very small number written out in full, to two significant digits."""
    return "0" if gap == 0 else f"{float(f'{gap:.2g}'):.10f}".rstrip("0")


def variables(result) -> dict:
    ring = result("a100", CH, "03_ring_step_by_step")
    ident = result("a100", CH, "02_identity")
    link = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]
    v: dict = {"link": f"{link:.0f}", "elements_m": f"{ring['elements'] / 1e6:.0f}"}
    for name, c in ring["checks"].items():
        v[f"ring_{name}"] = {"gap": _plain(c["gap"]), "sent": f"{c['sent']:.2f}"}
    for name, gap in ident["gaps"].items():
        v[f"ident_{name}"] = {"gap": _plain(gap)}
    for g in COUNTS:
        ways = _ways(result, g)
        root, by_hand, built = (ways[k] for k in ("through gpu0, by hand", "ring, by hand",
                                                  "built in"))
        rows = _timing(result, g)["rows"]
        big, small = rows[-1], rows[0]
        v[f"g{g}"] = {
            "root_ms": _ms(root["ms"]), "ring_ms": _ms(by_hand["ms"]),
            "built_ms": f"{built['ms']:.1f}",
            "root_sent": f"{root['busiest_sent']:.0f}", "root_all": f"{root['all_sent']:.0f}",
            "ring_sent": f"{by_hand['busiest_sent']:.2f}",
            "ring_all": f"{by_hand['all_sent']:.1f}",
            "root_over_ring": f"{root['ms'] / by_hand['ms']:.1f}",
            "hand_over_built": f"{by_hand['ms'] / built['ms']:.1f}",
            "ar_ms": f"{big['all_reduce']:.1f}", "rs_ms": f"{big['reduce_scatter']:.1f}",
            "ag_ms": f"{big['all_gather']:.1f}",
            "both_ms": f"{big['reduce_scatter'] + big['all_gather']:.1f}",
            "ring_gb": f"{big['ring_gb']:.2f}", "rate": f"{big['rate']:.0f}",
            "predicted_ms": f"{big['ring_gb'] / link * 1000:.1f}",
            "gap_ms": f"{big['all_reduce'] - big['ring_gb'] / link * 1000:.1f}",
            "small_us": f"{small['all_reduce'] * 1000:.0f}",
            "rate_share": f"{big['rate'] / link * 100:.0f}",
            "small_ms": f"{small['all_reduce']:.2f}", "small_rate": f"{small['rate']:.0f}",
            "small_ideal_us": f"{small['ring_gb'] / link * 1e6:.0f}",
        }
    shapes = result("a100", CH, "06_latency_or_bandwidth_g8")
    tiny = [i for i, size in enumerate(shapes["sizes"].values()) if size < 2**20]

    def quietest(times):
        """Below 1 MB there is almost nothing to carry: the quietest of those sizes."""
        return min(times[i] for i in tiny)

    for name, times in shapes["times"].items():
        key = name.replace("-", "_").replace(" ", "_")
        v[f"shape_{key}"] = {"small_ms": f"{quietest(times):.2f}", "big_ms": f"{times[-1]:.1f}",
                             "small_worst_ms": f"{max(times[i] for i in tiny):.2f}"}
        if name in shapes["fits"]:
            fit = shapes["fits"][name]
            v[f"shape_{key}"] |= {"steps": fit["steps"], "tensors": f"{fit['tensors']:g}",
                                  "latency_us": f"{fit['latency_ms'] * 1000:.0f}",
                                  "gb_per_s": f"{fit['gb_per_s']:.0f}"}
    lat = [f["latency_ms"] * 1000 for f in shapes["fits"].values()]
    v["latency_low"], v["latency_high"] = f"{min(lat):.0f}", f"{max(lat):.0f}"
    ring_t, tree_t = shapes["times"]["ring"], shapes["times"]["tree"]
    v["shape_small"], v["shape_big"] = list(shapes["sizes"])[0], list(shapes["sizes"])[-1]
    v["tree_small_gain"] = f"{quietest(ring_t) / quietest(tree_t):.1f}"
    v["shape_tiny_last"] = list(shapes["sizes"])[tiny[-1]]
    v["tree_big_loss"] = f"{tree_t[-1] / ring_t[-1]:.1f}"
    fits = shapes["fits"]
    v["steps_ratio"] = f"{fits['ring']['steps'] / fits['tree']['steps']:.1f}"
    rates = [f["gb_per_s"] for f in fits.values()]
    v["fit_rate_low"], v["fit_rate_high"] = f"{min(rates):.0f}", f"{max(rates):.0f}"
    P = result("a100", "02-memory-wall", "01_bytes_per_parameter")["parameters"]
    rate = _timing(result, 8)["rows"][-1]["rate"]
    v["grad_ms"] = f"{2 * 7 / 8 * P * 4 / GB / rate * 1000:.0f}"
    g2, g8 = _timing(result, 2)["rows"][-1], _timing(result, 8)["rows"][-1]
    v["time_growth"] = f"{g8['all_reduce'] / g2['all_reduce']:.1f}"
    v["big_mb"] = f"{_timing(result, 8)['rows'][-1]['mb']:,}"
    v["small_mb"] = _timing(result, 8)["rows"][0]["mb"]
    return {"c03": v}
