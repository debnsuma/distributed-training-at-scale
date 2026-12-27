"""Chapter 8, context parallelism: figures, the ring animation, code panels and numbers."""

from __future__ import annotations

import math

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "08-context-parallelism"
GB = 2**30
COUNTS = (2, 4, 8)  # the GPU counts the chapter's runs use
LONG, MID = 65_536, 32_768


def _row(rows: list, **match) -> dict:
    return next(r for r in rows if all(r[k] == v for k, v in match.items()))


def _swaps(result) -> dict:
    return {g: result("a100", CH, f"08_to_heads_g{g}") for g in COUNTS}


def _runs(result) -> tuple[dict, dict]:
    gather = {g: result("a100", CH, f"05_gather_g{g}") for g in COUNTS}
    ring = {g: result("a100", CH, f"06_ring_g{g}") for g in COUNTS}
    return gather, ring


# Pictures


def _outline(f: Fig, x: float, y: float, w: float, h: float) -> None:
    """A black edge round a tinted area, the way the kit's own memory bar draws one."""
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.4"/>')


def square(table: dict) -> Fig:
    """The score table at three sequence lengths, to scale, beside the memory of one GPU."""
    f = Fig(720, 314, "The table of attention scores at three sequence lengths, drawn to scale")
    rows = [r for r in table["table"] if r["tokens"] in (16_384, MID, LONG)]
    scale = 180 / math.sqrt(rows[-1]["bytes"] / GB)  # pixels per square root of a gigabyte
    base, x = 232, 24
    for r in rows:
        side = scale * math.sqrt(r["bytes"] / GB)
        big = r["tokens"] == LONG
        f.rect(x, base - side, side, side, "f-cell hot" if big else "f-cell cached")
        _outline(f, x, base - side, side, side)
        f.text(x + side / 2, base + 20, f"{r['tokens']:,} tokens", "f-lbl small", "middle")
        f.text(x + side / 2, base + 38, f"{r['bytes'] / GB:.0f} GB", "f-tick strong", "middle")
        x += max(side, 96) + 34
    card = scale * math.sqrt(table["card_gb"])
    x = 720 - 24 - card
    f.rect(x, base - card, card, card, "f-box dark")
    f.text(x + card / 2, base - card / 2 - 2, "one GPU", "f-lbl head inv", "middle")
    f.text(x + card / 2, base - card / 2 + 20, f"{table['card_gb']} GB in all", "f-lbl small inv",
           "middle")
    f.text(x + card / 2, base + 20, "for comparison", "f-lbl small mute", "middle")
    f.text(24, 302, f"One attention layer with {table['heads']} heads and "
           f"{table['score_bytes']} bytes a score. Area is memory.", "f-lbl small mute")
    return f


def split() -> Fig:
    """A sequence cut over four GPUs, and what each one holds."""
    f = Fig(720, 268, "One long sequence cut into four pieces, one for each GPU")
    cell, gap, x0 = 34, 22, 55
    f.tag(x0, 6, "one sequence of 16 tokens")
    for g in range(4):
        gx = x0 + g * (4 * cell + gap)
        for t in range(4):
            f.rect(gx + t * cell, 34, cell, 24, "f-cell")
            f.text(gx + t * cell + cell / 2, 51, g * 4 + t, "f-tick strong", "middle")
        f.wire([(gx + 2 * cell, 60), (gx + 2 * cell, 88)])
        f.rect(gx, 90, 4 * cell, 78, "f-box dark")
        f.text(gx + 2 * cell, 112, f"GPU {g}", "f-lbl inv", "middle")
        for i, name in enumerate("QKV"):
            f.rect(gx + 12 + i * 39, 126, 33, 26, "f-chip")
            f.text(gx + 12 + i * 39 + 16.5, 144, f"{name}{g}", "f-mono", "middle")
    w = 4 * (4 * cell + gap) - gap
    f.rect(x0, 186, w, 26, "f-box soft")
    f.text(x0 + w / 2, 204, "scaling, projections, feed-forward: each GPU works on its own tokens",
           "f-lbl small", "middle")
    f.rect(x0, 220, w, 26, "f-cell hot")
    _outline(f, x0, 220, w, 26)
    f.text(x0 + w / 2, 238, "attention: every query needs keys and values held by other GPUs",
           "f-lbl small", "middle")
    return f


def needs() -> Fig:
    """The causal score table of 16 tokens on 4 GPUs: which scores need another GPU's keys."""
    n, world, cell, x0, y0 = 16, 4, 15, 150, 58
    f = Fig(720, 330, "Which scores of a causal attention table need keys from another GPU")
    f.text(x0 + n * cell / 2, 16, "keys, grouped by the GPU that holds them", "f-lbl small mute",
           "middle")
    for g in range(world):
        f.text(x0 + (g * 4 + 2) * cell, 40, f"GPU {g}", "f-tick strong", "middle")
        f.text(x0 - 12, y0 + (g * 4 + 2) * cell + 4, f"queries on GPU {g}", "f-tick strong", "end")
    for r in range(n):
        for c in range(n):
            cls = "mask" if c > r else "" if c // 4 == r // 4 else "hot"
            f.rect(x0 + c * cell, y0 + r * cell, cell, cell, f"f-cell {cls}".strip())
    for g in range(world + 1):
        f.line(x0 + g * 4 * cell, y0, x0 + g * 4 * cell, y0 + n * cell, "f-axis")
        f.line(x0, y0 + g * 4 * cell, x0 + n * cell, y0 + g * 4 * cell, "f-axis")
    lx = x0 + n * cell + 40
    f.swatch(lx, y0 + 30, "f-cell", "keys on the same GPU")
    f.swatch(lx, y0 + 60, "f-cell hot", "keys on another GPU")
    f.swatch(lx, y0 + 90, "f-cell mask", "the future: never scored")
    remote = [sum(1 for r in range(g * 4, g * 4 + 4) for c in range(r + 1) if c // 4 != g)
              for g in range(world)]
    f.text(lx, y0 + 136, "scores that need another GPU", "f-lbl small mute")
    for g in range(world):
        f.text(lx, y0 + 158 + g * 20, f"GPU {g}: {remote[g]} of "
               f"{sum(r + 1 for r in range(g * 4, g * 4 + 4))}", "f-tick strong")
    return f


def three(table: dict) -> Fig:
    """Scores one GPU holds at once: the whole table, a gathered strip, one ring block."""
    f = Fig(720, 300, "Scores one GPU holds at once under three methods, drawn to scale")
    at = {r["gpus"]: r for r in table["split"]}
    side, top, world = 168, 44, 4
    parts = [("whole table, one GPU", side, side, at[1]["strip"], "f-cell cached", "S * S"),
             (f"all keys gathered, {world} GPUs", side, side / world, at[world]["strip"],
              "f-cell cached", "(S / G) * S"),
             (f"ring, {world} GPUs", side / world, side / world, at[world]["block"], "f-cell hot",
              "(S / G) * (S / G)")]
    for i, (name, w, h, size, cls, formula) in enumerate(parts):
        x = 36 + i * 232
        f.rect(x, top, side, side, "f-chip ghost")
        f.rect(x, top, w, h, cls)
        _outline(f, x, top, w, h)
        f.text(x + side / 2, top + side + 22, name, "f-lbl small", "middle")
        f.text(x + side / 2, top + side + 41, f"{size / GB:.0f} GB", "f-tick strong", "middle")
        f.text(x + side / 2, top + side + 58, formula, "f-tick", "middle")
    f.text(36, 24, f"{table['long']:,} tokens. The dashed square is the whole table.",
           "f-lbl small mute")
    return f


def balance(paper: dict) -> Fig:
    """Scores each GPU needs under the causal mask, in order and balanced."""
    n, world, cell, band = paper["tokens"], paper["gpus"], 11, 8
    f = Fig(720, 316, "Scores each GPU computes with tokens in order and with tokens balanced")
    for i, (layout, title) in enumerate((("in_order", "tokens handed out in order"),
                                         ("balanced", "one run from each end")) ):
        x0, y0 = 70 + i * 360, 62
        data = paper["layouts"][layout]
        f.tag(x0, 8, title)
        f.text(x0 + n * cell / 2, 50, "keys 0 to 15", "f-tick", "middle")
        for g in range(world):
            gy = y0 + g * (4 * cell + band)
            f.text(x0 - 10, gy + 2 * cell + 4, f"GPU {g}", "f-tick strong", "end")
            for j, token in enumerate(data["tokens"][g]):
                for c in range(n):
                    f.rect(x0 + c * cell, gy + j * cell, cell, cell,
                           "f-cell cached" if c <= token else "f-cell mask")
            _outline(f, x0, gy, n * cell, 4 * cell)
            f.text(x0 + n * cell + 10, gy + 2 * cell + 4, f"{data['needed'][g]} scores",
                   "f-tick strong")
    f.text(70, 304, "Each row is one query. A filled cell is a score that query needs.",
           "f-lbl small mute")
    return f


def swap() -> Fig:
    """Who holds what before and after the all-to-all: columns of tokens become rows of heads."""
    f = Fig(720, 292, "An all-to-all turns a split by tokens into a split by heads")
    world, cw, ch = 4, 56, 34
    for i, title in enumerate(("before: split by tokens", "after: split by heads")):
        x0, y0 = 96 + i * 372, 78
        f.tag(x0, 8, title)
        f.text(x0 + world * cw / 2, 50, "tokens, a quarter of the sequence each", "f-tick", "middle")
        for c in range(world):
            f.text(x0 + (c + 0.5) * cw, 68, f"{c * 4}-{c * 4 + 3}", "f-tick strong", "middle")
        for r in range(world):
            f.text(x0 - 10, y0 + (r + 0.5) * ch + 4, f"heads {2 * r}, {2 * r + 1}", "f-tick strong", "end")
            for c in range(world):
                owner = r if i else c
                f.rect(x0 + c * cw, y0 + r * ch, cw, ch, "f-cell hot" if owner == 1 else "f-cell")
                _outline(f, x0 + c * cw, y0 + r * ch, cw, ch)
                f.text(x0 + (c + 0.5) * cw, y0 + (r + 0.5) * ch + 5, f"GPU {owner}", "f-lbl small", "middle")
    f.wire([(96 + 4 * cw + 8, 78 + 2 * ch), (96 + 372 - 96, 78 + 2 * ch)])
    f.text(24, 250, "Each cell is the queries, keys and values of 2 heads for 4 tokens. Marigold is what GPU 1 holds.",
           "f-lbl small mute")
    f.text(24, 272, "Before, no GPU has a whole row. After, GPU 1 has every token of its heads and can attend alone.",
           "f-lbl small mute")
    return f


def _with_legend(f: Fig, names: list[tuple[str, str]]) -> Fig:
    """Name the series of a line chart in its top right corner."""
    x = f.w - 24
    for name, cls in reversed(names):
        width = 7.2 * len(name)
        f.text(x, 20, name, "f-tick strong", "end")
        f.o.append(f'<polyline points="{x - width - 34:g},16 {x - width - 8:g},16" '
                   f'class="f-series {cls}"/>')
        x -= width + 58
    return f


# The ring, one frame at a time

_BOX_W, _BOX_H = 220, 118
_AT = [(56, 44), (444, 44), (444, 258), (56, 258)]  # GPUs 0 to 3, clockwise
_SLOT = (108, 34, 100, 28)  # where a GPU holds its visiting block, inside its box


def _chip(f: Fig, x: float, y: float, block: int, remote: bool) -> None:
    f.rect(x, y, _SLOT[2], _SLOT[3], "f-chip hot" if remote else "f-chip")
    f.text(x + _SLOT[2] / 2, y + 19, f"K{block} V{block}", "f-mono", "middle")


def ring_frame(stage: int) -> Fig:
    """stage 0: own blocks folded. Odd stages: blocks in flight. Even: the arrivals folded.
    The last stage is the final division."""
    world, last = 4, 7
    f = Fig(720, 420, "Keys and values moving round a ring of four GPUs")
    hops = min(stage, last - 1) // 2  # hops completed
    flying = stage % 2 == 1 and stage < last
    # The four links of the ring, with the place a block sits while it is in flight.
    mid = [(310, 89), (504, 196), (310, 303), (116, 196)]  # top-left corner of that place
    wires = [[(276, 103), (444, 103)], [(554, 162), (554, 258)],
             [(444, 317), (276, 317)], [(166, 258), (166, 162)]]
    for rank in range(world):
        if flying:
            a, b = wires[rank]
            mx, my = mid[rank]
            if a[1] == b[1]:  # horizontal link: the block sits in the middle of it
                near, far = (mx, a[1]), (mx + _SLOT[2], a[1])
                if a[0] > b[0]:
                    near, far = far, near
            else:
                near, far = (a[0], my), (a[0], my + _SLOT[3])
                if a[1] > b[1]:
                    near, far = far, near
            f.wire([a, near], arrow=False)
            f.wire([far, b])
            _chip(f, mx, my, (rank - hops) % world, True)
        else:
            f.wire(wires[rank])
    for rank, (x, y) in enumerate(_AT):
        f.rect(x, y, _BOX_W, _BOX_H, "f-box")
        f.text(x + 12, y + 22, f"GPU {rank}", "f-lbl head")
        f.tag(x + 12, y + 39, f"Q{rank} stays")
        sx, sy = x + _SLOT[0], y + _SLOT[1]
        held = (rank - hops - (1 if flying else 0)) % world
        if flying:
            f.rect(sx, sy, _SLOT[2], _SLOT[3], "f-chip ghost")
        else:
            _chip(f, sx, sy, held, held != rank)
        f.text(x + 12, y + 84, "folded in so far", "f-lbl small mute")
        for block in range(world):
            met = (rank - block) % world <= hops  # this block has reached this GPU
            cls = "f-cell" if not met else "f-cell cached" if block <= rank else "f-cell mask"
            bx = x + 12 + block * 36
            f.rect(bx, y + 92, 30, 18, cls)
            _outline(f, bx, y + 92, 30, 18)
            f.text(bx + 15, y + 105.5, block, "f-tick strong", "middle")
        if stage == last:
            f.tag(x + _BOX_W - 12, y + 91, f"out {rank}", "end")
    f.swatch(250, 190, "f-chip hot", "a block that came from another GPU")
    f.swatch(250, 214, "f-cell cached", "folded into the running answer")
    f.swatch(250, 238, "f-cell mask", "all in the future: skipped")
    return f


def ring_frames() -> list[tuple[Fig, str]]:
    captions = [
        "Every GPU starts with its own block of keys and values and folds it in.",
        "Hop 1: every block moves one place round the ring. The queries stay put.",
        "Each GPU folds in what arrived. Block 3 is all in GPU 0's future, so GPU 0 skips it.",
        "Hop 2: the blocks move on. No GPU ever holds more than one visiting block.",
        "GPUs 2 and 3 fold in a second block. GPUs 0 and 1 received only future blocks.",
        "Hop 3, the last. G - 1 hops take every block to every GPU.",
        "GPU 3 has now folded in all four blocks, GPU 0 only its own.",
        "Each GPU divides once, sum of values by sum of weights. The result is ordinary attention.",
    ]
    return [(ring_frame(i), text) for i, text in enumerate(captions)]


def fold_flow() -> Fig:
    """The five things `fold` does, each with the rule it applies. Tall on purpose: it stands
    beside a listing of thirty lines."""
    steps = [("Trim what the mask hides", "rows and columns never needed",
              "queries before it, keys after mine"),
             ("Score this block", "my queries against these keys",
              "the future is set to minus infinity"),
             ("Raise the maximum", "largest score seen so far",
              "m' = max(m, largest in the block)"),
             ("Shrink what was kept", "measure it against the new maximum",
              "sum and values times exp(m - m')"),
             ("Add this block", "running sum, running values",
              "add exp(x - m') and exp(x - m') * v")]
    bw, bh, gap, x = 290, 84, 34, 54
    f = Fig(x + bw + 20, 32 + len(steps) * (bh + gap) - gap,
            "Folding one block into the running answer")
    for i, (title, sub, rule) in enumerate(steps):
        y = 16 + i * (bh + gap)
        with f.step(i + 1):
            f.rect(x, y, bw, bh, "f-box")
            f.text(x + bw / 2, y + 28, title, "f-lbl head", "middle")
            f.text(x + bw / 2, y + 48, sub, "f-lbl mute", "middle")
            f.text(x + bw / 2, y + 68, rule, "f-tick", "middle")
            f.badge(x - 28, y + bh / 2, i + 1)
        if i < len(steps) - 1:
            f.wire([(x + bw / 2, y + bh), (x + bw / 2, y + bh + gap - 1)])
    return f


# What the build collects


def figures(result) -> dict:
    table = result("a100", CH, "01_score_table")
    paper = result("a100", CH, "03_ring_on_paper")
    whole = [r for r in result("a100", CH, "04_whole")["rows"] if r["fits"]]
    gather, ring = _runs(result)
    over = result("a100", CH, "07_overlap_g8")["rows"]
    labels = [str(g) for g in COUNTS]

    def series(runs, key, tokens, **match):
        return [_row(runs[g]["rows"], tokens=tokens, **match)[key] for g in COUNTS]

    return {
        "c08_square": square(table),
        "c08_split": split(),
        "c08_needs": needs(),
        "c08_three": three(table),
        "c08_balance": balance(paper),
        "c08_swap": swap(),
        "c08_fold": fold_flow(),
        "c08_loop": flow("One trip round the ring, on one GPU", [
            ("Start with my own block", "keys and values of my tokens"),
            ("Pass it on, without waiting", "send right, receive from the left"),
            ("Fold in the block in hand", "while the next one is in flight"),
            ("Wait for the next block", "then swap the two buffers"),
            ("Divide once", "after the last block")], loop=(2, 4)),
        "c08_whole": charts.line_chart(
            "Peak memory of attention over a whole sequence on one GPU",
            [f"{r['tokens']:,}" for r in whole],
            [("peak", [r["peak"] / GB for r in whole], "a")],
            "GB at the highest point", "tokens in the sequence", unit="GB", fmt="{:.1f}"),
        "c08_memory": _with_legend(charts.line_chart(
            "Peak memory on one GPU, gathered and ring",
            labels,
            [("gathered", [v / GB for v in series(gather, "peak", LONG)], "a"),
             ("ring", [v / GB for v in series(ring, "peak", LONG, layout="balanced")], "b")],
            "GB at the highest point", f"GPUs sharing {LONG:,} tokens", end_labels=False),
            [("every key gathered", "a"), ("ring", "b")]),
        "c08_time": _with_legend(charts.line_chart(
            "Time for one attention layer, gathered and ring",
            labels,
            [("gathered", series(gather, "ms", LONG), "a"),
             ("ring", series(ring, "ms", LONG, layout="balanced"), "b")],
            "milliseconds", f"GPUs sharing {LONG:,} tokens", end_labels=False),
            [("every key gathered", "a"), ("ring, balanced", "b")]),
        "c08_overlap": _with_legend(charts.line_chart(
            "Computing on a block and passing a block on, by block size",
            [f"{r['block']:,}" for r in over],
            [("compute", [r["compute_ms"] for r in over], "a"),
             ("transfer", [r["transfer_ms"] for r in over], "b")],
            "milliseconds", "tokens in a block", end_labels=False),
            [("fold in one block", "a"), ("pass one block on", "b")]),
    }


def animations(result) -> dict:
    return {"c08_ring": ring_frames()}


PANELS = {
    "c08_fold": ("c08_fold", f"code/{CH}/ring_attention.py", "fold",
                 {1: ["first = int(", "keep = int(", "return 0", "q = q[...", "k, v = k[..."],
                  2: ["scale = ", "scores = (q", "hidden = ", "scores.masked_fill_"],
                  3: ["largest = ", "new_top = "],
                  4: ["shrink = "],
                  5: ["weights = ", "total.mul_", "total.add_", "mix.mul_", "top.copy_"]},
                 "code-wide"),
    "c08_loop": ("c08_loop", f"code/{CH}/06_ring.py", "ring_attention",
                 {1: ["run = start(q)", "holding = torch.stack", "arriving = torch.empty_like"],
                  2: ["moving = pass_on"],
                  3: ["keys, values = holding", "n = fold(", "work.append(n)"],
                  4: ["for transfer in moving", "transfer.wait()", "holding, arriving = arriving"],
                  5: ["return finish(run)"]},
                 "code-wide"),
}

LISTINGS = {
    "c08_positions": (f"code/{CH}/ring_attention.py", "positions"),
    "c08_pass_on": (f"code/{CH}/ring_attention.py", "pass_on"),
    "c08_swap": (f"code/{CH}/08_to_heads.py", ("def tokens_to_heads", "return heads_to_tokens")),
    "c08_gathered": (f"code/{CH}/05_gather.py", ("def gather(piece, order)", "return finish(run)")),
    "c08_backward": (f"code/{CH}/09_backward.py", "backward_ring"),
}

_TORCHRUN = "uv run torchrun --nproc_per_node={} code/" + CH + "/{}.py"
OUTPUTS = {
    "c08_table": ("a100", CH, "01_score_table"),
    "c08_softmax": ("a100", CH, "02_online_softmax"),
    "c08_paper": ("a100", CH, "03_ring_on_paper"),
    "c08_whole": ("a100", CH, "04_whole"),
    "c08_gather_g2": ("a100", CH, "05_gather_g2", None, _TORCHRUN.format(2, "05_gather")),
    "c08_ring_g8": ("a100", CH, "06_ring_g8", None, _TORCHRUN.format(8, "06_ring")),
    "c08_overlap": ("a100", CH, "07_overlap_g8", None, _TORCHRUN.format(8, "07_overlap")),
    "c08_swap_g8": ("a100", CH, "08_to_heads_g8", None, _TORCHRUN.format(8, "08_to_heads")),
    "c08_spark": ("spark", CH, "06_ring_g2", None, _TORCHRUN.format(2, "06_ring")),
    "c08_backward_g8": ("a100", CH, "09_backward_g8", None, _TORCHRUN.format(8, "09_backward")),
}


def _gb(v: float, digits: int = 1) -> str:
    return f"{v / GB:.{digits}f}"


def _ms(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def _sci(v: float) -> str:
    """A tiny number, written the way the scripts print it: 2.4e-07."""
    return f"{v:.1e}"


def variables(result) -> dict:
    table = result("a100", CH, "01_score_table")
    soft = result("a100", CH, "02_online_softmax")
    paper = result("a100", CH, "03_ring_on_paper")
    whole = {r["tokens"]: r for r in result("a100", CH, "04_whole")["rows"]}
    gather, ring = _runs(result)
    over = result("a100", CH, "07_overlap_g8")["rows"]
    bandwidth = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]

    v: dict = {
        "heads": table["heads"], "long": f"{table['long']:,}", "mid": f"{MID:,}",
        "long_scores_billion": f"{_row(table['table'], tokens=LONG)['scores'] / 1e9:.0f}",
        "table": {f"t{r['tokens']}": _gb(r["bytes"], 0 if r["bytes"] >= GB else 2)
                  for r in table["table"]},
        "split": {f"g{r['gpus']}": {"share": f"{r['share']:,}", "strip": _gb(r["strip"], 0),
                                    "block": _gb(r["block"], 0)} for r in table["split"]},
    }
    first, second = soft["steps"]
    v["soft"] = {
        "answer": f"{soft['at_once']:.1f}", "sum": f"{sum(soft['weights']):.0f}",
        "total1": f"{first['total']:.2f}", "mix1": f"{first['mix']:.2f}",
        "total2": f"{second['total']:.3f}", "mix2": f"{second['mix']:.3f}",
        "early": f"{first['mix'] / first['total']:.1f}",
        "naive": soft["naive_big"], "safe": f"{soft['safe_big']:.2f}",
    }
    order, even = paper["layouts"]["in_order"], paper["layouts"]["balanced"]
    v["paper"] = {
        "tokens": paper["tokens"], "gpus": paper["gpus"],
        "error": _sci(max(order["error"], even["error"])),
        "needed_first": order["needed"][0], "needed_last": order["needed"][-1],
        "needed_ratio": f"{order['needed'][-1] / order['needed'][0]:.1f}",
        "needed_even": even["needed"][0], "needed_total": sum(order["needed"]),
        "computed_first": order["computed"][0], "computed_last": order["computed"][-1],
        "computed_even": even["computed"][0],
    }
    fits = sorted(t for t, r in whole.items() if r["fits"])
    v["whole"] = {f"t{t}": {"peak": _gb(whole[t]["peak"]), "ms": _ms(whole[t]["ms"]),
                            "table": _gb(whole[t]["table"], 0)} for t in fits}
    v["whole"]["largest"] = f"{fits[-1]:,}"
    v["whole"]["growth_memory"] = f"{whole[fits[-1]]['peak'] / whole[fits[-2]]['peak']:.1f}"
    v["whole"]["growth_time"] = f"{whole[fits[-1]]['ms'] / whole[fits[-2]]['ms']:.1f}"
    v["whole"]["long_fits"] = "yes" if whole[LONG]["fits"] else "no"

    for g in COUNTS:
        check = ring[g]["rows"][0]["tokens"]
        entry: dict = {
            "check_tokens": f"{check:,}",
            "gather_error": _sci(_row(gather[g]["rows"], tokens=check)["error"]),
            "ring_error": _sci(max(r["error"] for r in ring[g]["rows"] if "error" in r))}
        for tokens, tag in ((MID, "mid"), (LONG, "long")):
            a = _row(gather[g]["rows"], tokens=tokens)
            b = _row(ring[g]["rows"], tokens=tokens, layout="balanced")
            c = _row(ring[g]["rows"], tokens=tokens, layout="in_order")
            entry[tag] = {
                "gather_peak": _gb(a["peak"]), "gather_ms": _ms(a["ms"]),
                "ring_peak": _gb(b["peak"]), "ring_ms": _ms(b["ms"]),
                "order_peak": _gb(c["peak"]), "order_ms": _ms(c["ms"]),
                "peak_ratio": f"{a['peak'] / b['peak']:.1f}",
                "ring_vs_gather": f"{a['ms'] / b['ms']:.1f}",
                "balance_gain": f"{c['ms'] / b['ms']:.2f}",
                "order_busiest": f"{c['busiest'] / 1e6:,.0f}",
                "order_idlest": f"{c['idlest'] / 1e6:,.0f}",
                "even_busiest": f"{b['busiest'] / 1e6:,.0f}",
            }
        entry["check_ring_ms"] = f"{_row(ring[g]['rows'], tokens=check, layout='balanced')['ms']:.0f}"
        entry["check_gather_ms"] = f"{_row(gather[g]['rows'], tokens=check)['ms']:.0f}"
        entry["check_block"] = f"{check // g:,}"
        if whole[MID]["fits"]:
            mid_ring = _row(ring[g]["rows"], tokens=MID, layout="balanced")
            entry["mid"]["speedup"] = f"{whole[MID]['ms'] / mid_ring['ms']:.1f}"
        v[f"g{g}"] = entry

    swaps = _swaps(result)
    tensor = table["heads"] * 64 * table["score_bytes"]  # bytes of one token's keys, all heads
    for g in COUNTS:
        row = _row(swaps[g]["rows"], tokens=LONG)
        ring_row = _row(ring[g]["rows"], tokens=LONG, layout="balanced")
        share = LONG // g
        v[f"g{g}"]["swap"] = {
            "peak": _gb(row["peak"]), "ms": _ms(row["ms"]),
            "error": _sci(swaps[g]["rows"][0]["error"]),
            "vs_ring_ms": f"{row['ms'] / ring_row['ms']:.1f}",
            "gather_ms": _ms(_row(gather[g]["rows"], tokens=LONG)["ms"]),
            "vs_ring_peak": f"{row['peak'] / ring_row['peak']:.1f}",
            # megabytes one GPU sends for one layer: K and V for G - 1 hops, against
            # Q, K, V and the output, each minus the part that stays at home
            "ring_sent_mb": f"{2 * (g - 1) * share * tensor / 2**20:.0f}",
            "swap_sent_mb": f"{4 * (g - 1) / g * share * tensor / 2**20:.0f}",
            "heads_each": table["heads"] // g,
        }

    # What one GPU sends in one trip round a ring of 8: seven hops of its block.
    hops = 7
    hop = _row(over, block=LONG // 8)
    by_bandwidth = hop["sent"] / GB / bandwidth * 1000
    long_ring = _row(ring[8]["rows"], tokens=LONG, layout="balanced")
    v["sent"] = {
        "block_mb": f"{hop['sent'] / 2**20:.0f}", "trip_mb": f"{hops * hop['sent'] / 2**20:.0f}",
        "hop_ms": f"{hop['transfer_ms']:.2f}", "by_bandwidth_ms": f"{by_bandwidth:.2f}",
        "trip_ms": f"{hops * hop['transfer_ms']:.1f}",
        "share_percent": f"{100 * hops * hop['transfer_ms'] / long_ring['ms']:.0f}",
    }
    # The way back: the second trip round the ring, against the first.
    for g in COUNTS:
        rows = result("a100", CH, f"09_backward_g{g}")["rows"]
        far = _row(rows, tokens=LONG)
        forward_peak = _row(ring[g]["rows"], tokens=LONG, layout="balanced")["peak"]
        v[f"g{g}"]["back"] = {
            "error": _sci(rows[0]["error"]), "check_tokens": f"{rows[0]['tokens']:,}",
            "forward_ms": _ms(far["forward_ms"]), "backward_ms": _ms(far["backward_ms"]),
            "both_ms": _ms(round(far["forward_ms"]) + round(far["backward_ms"])),
            "ratio": f"{far['backward_ms'] / far['forward_ms']:.1f}",
            "peak": _gb(far["peak"]), "peak_ratio": f"{far['peak'] / forward_peak:.1f}",
        }
    v["overlap"] = {f"b{r['block']}": {
        "sent_mb": f"{r['sent'] / 2**20:.0f}", "compute": f"{r['compute_ms']:.2f}",
        "transfer": f"{r['transfer_ms']:.2f}",
        "together": f"{r['together_ms']:.2f}",
        "sum": f"{r['compute_ms'] + r['transfer_ms']:.2f}",
        "extra": f"{r['together_ms'] - r['compute_ms']:.2f}",
        "ratio": f"{r['compute_ms'] / r['transfer_ms']:.0f}",
        "share_percent": f"{100 * r['transfer_ms'] / r['compute_ms']:.0f}"} for r in over}
    small, large = over[0], over[-1]
    v["overlap"][f"b{small['block']}"]["by_bandwidth"] = (
        f"{small['sent'] / GB / bandwidth * 1000:.2f}")
    v["overlap"] |= {
        "smallest": f"{small['block']:,}", "largest": f"{large['block']:,}",
        "small": v["overlap"][f"b{small['block']}"], "large": v["overlap"][f"b{large['block']}"],
        "block_growth": f"{large['block'] // small['block']}",
        "compute_growth": f"{large['compute_ms'] / small['compute_ms']:.0f}",
        "transfer_growth": f"{large['transfer_ms'] / small['transfer_ms']:.1f}",
    }
    return {"c08": v}
