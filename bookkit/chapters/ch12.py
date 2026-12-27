"""Chapter 12, combining the methods: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.svg import Fig

CH = "12-combining-parallelism"
GB = 2**30
SMALL, LARGE = "fits on one GPU", "is too large for one GPU"
KINDS = (("tp", "tensor-parallel all-reduce", "f-cell hot"),
         ("pp", "at the pipe: handing over, or waiting", "f-cell cached"),
         ("dp", "data-parallel all-reduce", "f-box dark"))


def key(layout) -> str:
    return " * ".join(str(n) for n in layout)


def outline(f: Fig, x, y, w, h):
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" class="f-wire"/>')


def hot_line(f: Fig, pts):
    d = " ".join(f"{x:g},{y:g}" for x, y in pts)
    f.o.append(f'<polyline points="{d}" class="f-series b" style="stroke-width:7"/>')


# The three cuts, drawn on one model: B sequences deep, L layers tall, D wide.

def model_block(f: Fig, x, y, w, h, vcuts=1, hcuts=1, hot=None, labels=None):
    """A model as a rectangle D wide and L tall, cut into vcuts columns and hcuts rows."""
    cw, ch = w / vcuts, h / hcuts
    for r in range(hcuts):
        for c in range(vcuts):
            cls = "f-cell hot" if hot == (r, c) else "f-cell"
            f.rect(x + c * cw, y + r * ch, cw, ch, cls)
            outline(f, x + c * cw, y + r * ch, cw, ch)
            if labels:
                f.text(x + c * cw + cw / 2, y + r * ch + ch / 2 + 5, labels[r][c], "f-lbl small",
                       "middle")
    f.line(x, y + h, x + w, y + h, "f-edge eD")
    f.line(x, y, x, y + h, "f-edge eL")


def cuts() -> Fig:
    """Data parallelism cuts the batch, the pipeline cuts the layers, tensor parallelism the width."""
    f = Fig(720, 330, "Three ways of splitting cut three different dimensions")
    w, h, y = 96, 132, 96
    # one GPU
    f.text(20, 30, "one GPU", "f-lbl head")
    f.text(20, 50, "the whole model,", "f-lbl small mute")
    f.text(20, 67, "the whole batch", "f-lbl small mute")
    model_block(f, 38, y, w, h)
    f.text(38 + w / 2, y + h + 20, "D", "f-dim dD", "middle")
    f.text(28, y + h / 2 + 5, "L", "f-dim dL", "end")
    # data parallelism: two whole copies, half the batch each
    x = 196
    f.text(x - 14, 30, "data", "f-lbl head")
    f.text(x - 14, 50, "copies of the model,", "f-lbl small mute")
    f.text(x - 14, 67, "a share of B each", "f-lbl small mute")
    for k in (1, 0):
        model_block(f, x + 30 * k, y - 16 * k, w, h, hot=(0, 0) if k == 0 else None)
    f.text(x + w / 2, y + h + 20, "D", "f-dim dD", "middle")
    f.text(x - 10, y + h / 2 + 5, "L", "f-dim dL", "end")
    f.text(x + 30 + w + 8, y + 4, "B / 2", "f-dim dB")
    # pipeline: cut across the layers
    x = 424
    f.text(x - 14, 30, "pipeline", "f-lbl head")
    f.text(x - 14, 50, "each GPU holds", "f-lbl small mute")
    f.text(x - 14, 67, "some of the layers", "f-lbl small mute")
    model_block(f, x, y, w, h, hcuts=2, hot=(0, 0))
    f.text(x + w / 2, y + h + 20, "D", "f-dim dD", "middle")
    f.text(x - 10, y + h / 4 + 5, "L / 2", "f-dim dL", "end")
    # tensor: cut across the width
    x = 596
    f.text(x - 14, 30, "tensor", "f-lbl head")
    f.text(x - 14, 50, "each GPU holds a", "f-lbl small mute")
    f.text(x - 14, 67, "slice of every layer", "f-lbl small mute")
    model_block(f, x, y, w, h, vcuts=2, hot=(0, 0))
    f.text(x + w / 4, y + h + 20, "D / 2", "f-dim dD", "middle")
    f.text(x - 10, y + h / 2 + 5, "L", "f-dim dL", "end")
    f.text(20, 290, "The marigold piece is what one GPU holds. Each method cuts a different "
           "dimension,", "f-lbl small mute")
    f.text(20, 308, "so the cuts can be made at the same time: 2 copies * 2 stages * 2 slices "
           "is 8 pieces.", "f-lbl small mute")
    return f


# Two flows of numbered steps: one beside the code of a training step, one for the recipe.

STEP_BOXES = [
    ("Forward, down the pipe", ["for each microbatch: receive an activation,",
                                "run my layers (their slices all-reduce),",
                                "send the result to the next stage"]),
    ("Loss, on the last stage", ["no stage after me: compare the scores",
                                 "with the targets and keep this",
                                 "microbatch's share of the loss"]),
    ("Backward, up the pipe", ["for each microbatch: receive a gradient,",
                               "run my layers backwards,",
                               "send the gradient of my input back"]),
    ("Average the copies", ["one all-reduce for each tensor, with the",
                            "GPUs that hold the same piece in the",
                            "other copies, then divide by DP"]),
]


def step_flow() -> Fig:
    """The four things `gradients` does, tall enough to stand beside its listing."""
    bw, bh, gap, x = 300, 104, 30, 60
    f = Fig(410, 24 + len(STEP_BOXES) * (bh + gap), "One training step on one GPU of a combined layout")
    for i, (title, lines) in enumerate(STEP_BOXES):
        y = 16 + i * (bh + gap)
        with f.step(i + 1):
            f.rect(x, y, bw, bh, "f-box")
            f.text(x + bw / 2, y + 28, title, "f-lbl head", "middle")
            for k, line in enumerate(lines):
                f.text(x + bw / 2, y + 52 + 18 * k, line, "f-lbl small mute", "middle")
            f.badge(x - 28, y + bh / 2, i + 1)
        if i < len(STEP_BOXES) - 1:
            f.wire([(x + bw / 2, y + bh), (x + bw / 2, y + bh + gap - 1)])
    return f


def recipe() -> Fig:
    """The three steps of choosing a layout, left to right, at the type size of the other figures."""
    steps = [("Fit one step in memory", "raise PP * TP until it does", "by arithmetic"),
             ("Reach the batch you want", "DP copies, each with its share", "by arithmetic"),
             ("Tune for speed", "estimate, try the best few", "by measurement")]
    bw, bh, gap, x0, y = 200, 70, 46, 14, 44
    f = Fig(720, 150, "Choosing a layout in three steps")
    for i, (title, sub, how) in enumerate(steps):
        x = x0 + i * (bw + gap)
        f.badge(x + 10, y - 20, i + 1)
        f.text(x + 28, y - 15, how, "f-lbl small mute")
        f.box(x, y, bw, bh, title, sub)
        if i < len(steps) - 1:
            f.wire([(x + bw, y + bh / 2), (x + bw + gap - 1, y + bh / 2)])
    return f


# The cube: 8 GPUs as 2 * 2 * 2. Each direction of edge is one kind of conversation.

BOX_W, BOX_H = 86, 44


def corner(rank):
    """Centre of the box of a rank in the 2 * 2 * 2 layout: tp across, stage down, copy back."""
    dp, pp, tp = rank // 4, rank // 2 % 2, rank % 2
    return 100 + tp * 200 + dp * 140, 150 + pp * 170 - dp * 76


EDGES = {"tp": [(0, 1), (2, 3), (4, 5), (6, 7)], "pp": [(0, 2), (1, 3), (4, 6), (5, 7)],
         "dp": [(0, 4), (1, 5), (2, 6), (3, 7)]}


def cube(hot=(), busy=(), packets=(), note="") -> Fig:
    """hot: edges drawn in marigold. busy: ranks drawn dark. packets: (edge, share along it)."""
    f = Fig(720, 420, "Eight GPUs arranged as two copies, two stages and two slices")
    for back in (True, False):  # the far copy first, so the near one is drawn over it
        for kind in ("dp", "pp", "tp"):
            for a, b in EDGES[kind]:
                if (kind == "dp" and not back) or (kind != "dp" and (a >= 4) != back):
                    continue
                (xa, ya), (xb, yb) = corner(a), corner(b)
                if (a, b) in hot:
                    hot_line(f, [(xa, ya), (xb, yb)])
                else:
                    f.line(xa, ya, xb, yb, "f-axis")
        for rank in range(8):
            if (rank >= 4) != back:
                continue
            x, y = corner(rank)
            dark = rank in busy
            f.rect(x - BOX_W / 2, y - BOX_H / 2, BOX_W, BOX_H, "f-box dark" if dark else "f-box")
            f.text(x, y - 1, f"GPU {rank}", "f-lbl inv" if dark else "f-lbl", "middle")
            f.text(x, y + 15, f"{rank // 4}, {rank // 2 % 2}, {rank % 2}",
                   "f-lbl small inv" if dark else "f-lbl small mute", "middle")
    for (a, b), share in packets:
        (xa, ya), (xb, yb) = corner(a), corner(b)
        x, y = xa + (xb - xa) * share, ya + (yb - ya) * share
        f.rect(x - 9, y - 9, 18, 18, "f-cell hot")
        outline(f, x - 9, y - 9, 18, 18)
    # what the three directions mean
    f.text(548, 250, "across: the slices", "f-lbl small")
    f.text(548, 268, "of one stage (TP)", "f-lbl small mute")
    f.text(548, 300, "down: the stages", "f-lbl small")
    f.text(548, 318, "of one copy (PP)", "f-lbl small mute")
    f.text(548, 350, "back: the copies", "f-lbl small")
    f.text(548, 368, "of one slice (DP)", "f-lbl small mute")
    f.text(20, 26, "front face: copy 0", "f-lbl small mute")
    f.text(300, 26, "back face: copy 1", "f-lbl small mute")
    f.text(20, 404, note or "Under each GPU: its copy, stage and slice.", "f-lbl small mute")
    return f


STAGE0, STAGE1 = (0, 1, 4, 5), (2, 3, 6, 7)
FRAMES = [
    (dict(busy=STAGE0), "Each copy takes its half of the batch. The first stages start on microbatch 0."),
    (dict(busy=STAGE0, hot=[(0, 1), (4, 5)], packets=[((0, 1), 0.5), ((4, 5), 0.5)]),
     "Inside every layer, the two slices of a stage add their halves: an all-reduce across."),
    (dict(hot=EDGES["pp"], packets=[(e, 0.7) for e in EDGES["pp"]]),
     "The activation goes down the pipe. Each slice sends to the same slice of the next stage."),
    (dict(busy=range(8), hot=EDGES["tp"], packets=[(e, 0.5) for e in EDGES["tp"]]),
     "Second stages run microbatch 0 and get the loss, while the first stages run microbatch 1."),
    (dict(hot=EDGES["pp"], packets=[(e, 0.3) for e in EDGES["pp"]]),
     "Backward: the gradient of the activation comes back up the pipe."),
    (dict(busy=STAGE0, hot=[(0, 1), (4, 5)], packets=[((0, 1), 0.5), ((4, 5), 0.5)]),
     "The first stages finish the backward pass, with all-reduces across again."),
    (dict(hot=EDGES["dp"], packets=[(e, 0.5) for e in EDGES["dp"]]),
     "Each GPU averages its gradient with the GPU holding the same piece of the other copy."),
    (dict(busy=range(8)), "Every GPU updates the piece of the model it holds. No message is needed."),
]


# Charts made of rows of bars, drawn to scale from the measurements.

def bar_rows(label, names, rows, unit, parts=None, marks=None, mark_label="", fmt="{:.0f}",
             note="") -> Fig:
    """One horizontal bar per layout. rows: a list of lists of (value, css class) segments.
    marks: an optional value per row drawn as a tick, for an estimate beside a measurement."""
    x0, x1, top, rh = 96, 610, 48 if parts else 20, 26
    f = Fig(720, top + len(rows) * rh + (44 if note or marks else 20), label)
    most = max(max(sum(v for v, _ in row) for row in rows), max(marks or [0]))
    scale = (x1 - x0) / most
    if parts:
        x = x0
        for text, cls in parts:
            f.swatch(x, 22, cls, text)
            x += 40 + 7.4 * len(text)
    for i, (name, row) in enumerate(zip(names, rows, strict=True)):
        y = top + i * rh
        f.text(x0 - 10, y + 15, name, "f-tick strong", "end")
        x = x0
        for value, cls in row:
            f.rect(x, y, value * scale, rh - 8, cls)
            outline(f, x, y, value * scale, rh - 8)
            x += value * scale
        total = sum(v for v, _ in row)
        f.text(max(x, x0 + (marks[i] * scale if marks else 0)) + 8, y + 14,
               f"{fmt.format(total)} {unit}" if total else "does not fit", "f-tick strong")
        if marks:
            mx = x0 + marks[i] * scale
            f.line(mx, y - 3, mx, y + rh - 5, "f-axis")
    f.line(x0, top - 4, x0, top + len(rows) * rh - 4, "f-axis")
    yb = top + len(rows) * rh + 14
    if marks:
        f.line(x0, yb - 12, x0, yb + 4, "f-axis")
        f.text(x0 + 8, yb, mark_label, "f-lbl small mute")
    elif note:
        f.text(x0, yb, note, "f-lbl small mute")
    return f


def time_rows(run) -> Fig:
    """Where one GPU's time goes in a step, from the step with a stopwatch on every message."""
    rows, names = [], []
    for r in run["rows"]:
        names.append(key(r["layout"]))
        if not r["fits"]:
            rows.append([(0, "f-cell")])
            continue
        w = r["waited_ms"]
        compute = max(r["stopwatch_step_ms"] - sum(w.values()), 0)
        rows.append([(compute, "f-cell")] + [(w[k], cls) for k, _, cls in KINDS])
    parts = [("computing", "f-cell"), ("TP all-reduce", "f-cell hot"), ("at the pipe", "f-cell cached"),
             ("DP all-reduce", "f-box dark")]
    return bar_rows("Where the time of one step goes on an average GPU", names, rows, "ms", parts)


def sent_rows(run) -> Fig:
    rows, names = [], []
    for r in run["rows"]:
        names.append(key(r["layout"]))
        rows.append([(r["sent"][k] / GB, cls) for k, _, cls in KINDS] if r["fits"]
                    else [(0, "f-cell")])
    parts = [("TP all-reduce", "f-cell hot"), ("across the pipe", "f-cell cached"),
             ("DP all-reduce", "f-box dark")]
    return bar_rows("Bytes sent by all the GPUs in one step", names, rows, "GB", parts, fmt="{:.1f}")


def memory_rows(run) -> Fig:
    names = [key(r["layout"]) for r in run["rows"]]
    rows = [[(r["peak"] / GB if r["fits"] else 0, "f-bar")] for r in run["rows"]]
    marks = [r["estimate"] / GB for r in run["rows"]]
    return bar_rows("Peak memory on the fullest GPU, with the estimate", names, rows, "GB",
                    marks=marks, mark_label="the tick on each row is the estimate made before the run",
                    fmt="{:.1f}")


def speed_chart(run, title) -> Fig:
    rows = [r for r in run["rows"] if r["fits"]]
    return charts.bar_chart(title, [key(r["layout"]).replace(" ", "") for r in rows],
                            [r["tokens_per_s"] / 1000 for r in rows],
                            "thousand tokens per second", "layout, DP * PP * TP", fmt="{:.0f}")


def predicted_chart(run, plan_rows) -> Fig:
    est = {key(r["layout"]): r["seconds"] * 1000 for r in plan_rows}
    rows = sorted((r for r in run["rows"] if r["fits"]), key=lambda r: est[key(r["layout"])])
    f = charts.line_chart(
        "Time of one step: the estimate and the measurement",
        [key(r["layout"]).replace(" ", "") for r in rows],
        [("measured", [r["step_ms"] for r in rows], "a"),
         ("estimated", [est[key(r["layout"])] for r in rows], "b")],
        "ms for one step", "layout, in the order the estimate ranks them", end_labels=False)
    for i, (name, cls) in enumerate((("measured", "a"), ("estimated", "b"))):
        yy = 48 + i * 22
        f.o.append(f'<polyline points="90,{yy} 116,{yy}" class="f-series {cls}"/>')
        f.o.append(f'<circle cx="103" cy="{yy}" r="4" class="f-dot {cls}"/>')
        f.text(126, yy + 4, name, "f-tick strong")
    return f


def by_name(result):
    runs = {run["name"]: run for run in result("a100", CH, "03_layouts")["runs"]}
    plans = {p["name"]: p["rows"] for p in result("a100", CH, "04_choose")["plans"]}
    return runs, plans


def figures(result) -> dict:
    runs, plans = by_name(result)
    return {
        "c12_cuts": cuts(),
        "c12_cube": cube(),
        "c12_step_flow": step_flow(),
        "c12_recipe": recipe(),
        "c12_speed_small": speed_chart(runs[SMALL], "Speed of each layout, model that fits on one GPU"),
        "c12_speed_large": speed_chart(runs[LARGE], "Speed of each layout, model too large for one GPU"),
        "c12_time_small": time_rows(runs[SMALL]),
        "c12_sent_small": sent_rows(runs[SMALL]),
        "c12_memory_small": memory_rows(runs[SMALL]),
        "c12_memory_large": memory_rows(runs[LARGE]),
        "c12_predicted": predicted_chart(runs[SMALL], plans[SMALL]),
    }


def animations(result) -> dict:
    return {"c12_step": [(cube(note="One training step, with two microbatches in each copy.", **kw),
                          caption) for kw, caption in FRAMES]}


DIR = f"code/{CH}"
PANELS = {
    "c12_step": ("c12_step_flow", f"{DIR}/hybrid.py", "gradients",
                 {1: ["for i in range(M)", "x = ids[i]", "receive((*ids", "functional_call",
                      "send(out.detach()"],
                  2: ["after is None:  # last stage", "scores = ", "F_.cross_entropy"],
                  3: ["for _ in range(M)", "kept.pop(0)", "arrived = receive", "out.backward",
                      "send(x.grad"],
                  4: ["dp_group is not None", "for p in model.parameters()", "all_reduce(p.grad"]},
                 "code-wide"),
}
LISTINGS = {
    "c12_coords": (f"{DIR}/layout.py", ("def coords(", "rank % TP")),
    "c12_groups": (f"{DIR}/layout.py", "make_groups"),
    "c12_block": (f"{DIR}/hybrid.py", "Block.forward"),
    "c12_memory": (f"{DIR}/plan.py", "memory"),
    "c12_sent": (f"{DIR}/plan.py", "sent"),
}
RUN8 = "uv run torchrun --nproc_per_node=8 "
OUTPUTS = {
    "c12_layout": ("a100", CH, "01_rank_layout"),
    "c12_same": ("a100", CH, "02_same_gradient", None, RUN8 + f"{DIR}/02_same_gradient.py"),
    "c12_small": ("a100", CH, "03_layouts", ("model that fits", "fastest layout when the model fits"),
                  RUN8 + f"{DIR}/03_layouts.py"),
    "c12_large": ("a100", CH, "03_layouts", ("model that is too large", "fastest layout when the model is too"),
                  RUN8 + f"{DIR}/03_layouts.py"),
    "c12_choose": ("a100", CH, "04_choose"),
    "c12_micro": ("a100", CH, "05_microbatch_size", None, RUN8 + f"{DIR}/05_microbatch_size.py"),
    "c12_busy": ("a100", CH, "06_busy_host", None, RUN8 + f"{DIR}/06_busy_host.py"),
}


def variables(result) -> dict:
    runs, plans = by_name(result)
    same = result("a100", CH, "02_same_gradient")
    choose = result("a100", CH, "04_choose")
    layouts3 = result("a100", CH, "03_layouts")
    v: dict = {"machine": {k: f"{val:g}" for k, val in choose["machine"].items()},
               "warmup": layouts3["warmup"], "steps": layouts3["steps"],
               "layouts": len(result("a100", CH, "01_rank_layout")["layouts"]),
               "same_gap": f"{max(r['gap'] for r in same['rows']):.0e}",
               "same_largest": f"{same['largest']:.3f}",
               "same_layers": same["shape"]["layers"], "same_batch": same["batch"],
               "same_tokens": same["tokens"]}
    for tag, name in (("small", SMALL), ("large", LARGE)):
        run, est = runs[name], {key(r["layout"]): r for r in plans[name]}
        fit = [r for r in run["rows"] if r["fits"]]
        ranked = sorted(fit, key=lambda r: r["step_ms"])
        best, worst = ranked[0], ranked[-1]
        P = run["parameters"]
        e = {"parameters": f"{P / 1e9:.2f}", "layers": run["shape"]["layers"],
             "width": f"{run['shape']['width']:,}", "batch": run["batch"],
             "tokens": f"{run['tokens']:,}", "batch_tokens": f"{run['batch'] * run['tokens']:,}",
             "state_gb": f"{P * 16 / GB:.0f}", "state18_gb": f"{P * 18 / GB:.0f}",
             "weights_gb": f"{P * 4 / GB:.1f}",
             "stream_gb": f"{run['batch'] * run['tokens'] * run['shape']['width'] * 4 / GB:.2f}",
             "fit": len(fit), "not_fit": len(run["rows"]) - len(fit),
             "best": key(best["layout"]), "worst": key(worst["layout"]),
             "second": key(ranked[1]["layout"]), "third": key(ranked[2]["layout"]),
             "best_over_worst": f"{worst['step_ms'] / best['step_ms']:.1f}",
             "best_over_second": f"{100 * (ranked[1]['step_ms'] / best['step_ms'] - 1):.0f}",
             "plan_first": key(plans[name][0]["layout"]),
             "plan_agrees": "the same layout" if plans[name][0]["layout"] == best["layout"]
             else "a different layout",
             "est_error": f"{100 * max(abs(r['estimate'] / r['peak'] - 1) for r in fit):.0f}",
             "time_low": f"{min(r['step_ms'] / (est[key(r['layout'])]['seconds'] * 1000) for r in fit):.1f}",
             "time_high": f"{max(r['step_ms'] / (est[key(r['layout'])]['seconds'] * 1000) for r in fit):.1f}"}
        by_messages = sorted(fit, key=lambda r: sum(r["calls"].values()))
        for word, r in (("least", by_messages[0]), ("most", by_messages[-1])):
            e[f"stopwatch_{word}"] = f"{100 * (r['stopwatch_step_ms'] / r['step_ms'] - 1):.0f}"
        # how far apart the timed steps of one layout lie, as a share of the middle one
        e["spread"] = f"{100 * max((r['steps_ms'][-1] - r['steps_ms'][0]) / r['step_ms'] for r in fit):.0f}"
        order_est = [key(r["layout"]) for r in plans[name] if r["fits"]]
        order_real = [key(r["layout"]) for r in ranked]
        e["top3_shared"] = len(set(order_est[:3]) & set(order_real[:3]))
        e["best_rank_in_plan"] = order_est.index(key(best["layout"])) + 1
        e["plan_top3"] = ", ".join(order_est[:3])
        e["plan_last"] = order_est[-1]
        for r in run["rows"]:
            k = "l" + "".join(str(n) for n in r["layout"])
            row = {"estimate": f"{r['estimate'] / GB:.0f}", "fits": r["fits"]}
            if r["fits"]:
                w, n = r["waited_ms"], r["calls"]
                step = r["stopwatch_step_ms"]
                G = len(r["peaks"])
                row |= {
                    "peak": f"{r['peak'] / GB:.1f}", "held": f"{r['held'] / GB:.1f}",
                    "step": f"{r['step_ms']:.0f}", "speed": f"{r['tokens_per_s'] / 1000:.0f}",
                    "sent": f"{sum(r['sent'].values()) / GB:.1f}",
                    **{f"sent_{kind}": f"{r['sent'][kind] / GB:.1f}" for kind in r["sent"]},
                    **{f"calls_{kind}": f"{n[kind] // G:,}" for kind in n},
                    **{f"ms_{kind}": f"{w[kind]:.0f}" for kind in w},
                    **{f"share_{kind}": f"{100 * w[kind] / step:.0f}" for kind in w},
                    "share_talk": f"{100 * sum(w.values()) / step:.0f}",
                    "vs_best": f"{r['step_ms'] / best['step_ms']:.1f}",
                    "plan_ms": f"{est[key(r['layout'])]['seconds'] * 1000:.0f}",
                    "bubble": f"{100 * est[key(r['layout'])]['bubble']:.0f}",
                    "least_peak": f"{min(r['peaks']) / GB:.1f}",
                }
                if n["tp"]:
                    row["ms_per_tp_call"] = f"{w['tp'] * G / n['tp']:.2f}"
                if n["dp"]:
                    row["dp_gb_each"] = f"{r['sent']['dp'] / G / GB:.1f}"
                    row["dp_rate"] = f"{r['sent']['dp'] / G / GB / (w['dp'] / 1000):.0f}"
            e[k] = row
        v[tag] = e
    s = v["small"]
    pure = next(r for r in runs[SMALL]["rows"] if r["layout"] == [8, 1, 1])
    busy = (pure["step_ms"] - pure["waited_ms"]["dp"]) / 1000
    P, shape = runs[SMALL]["parameters"], runs[SMALL]["shape"]
    flops = 6 * (P - shape["vocab"] * shape["width"]) * runs[SMALL]["batch"] * runs[SMALL]["tokens"] / 8
    s["tflops"] = f"{flops / busy / 1e12:.0f}"
    big = next(r for r in runs[SMALL]["rows"] if r["layout"] == [1, 1, 8])
    s["tp_over_dp_memory"] = f"{big['peak'] / pure['peak']:.1f}"
    micro: dict = {}
    for r in result("a100", CH, "05_microbatch_size")["rows"]:
        e = micro.setdefault("l" + "".join(str(n) for n in r["layout"]), {})
        e[f"m{r['micro']}"] = f"{r['step_ms']:.0f}"
        e[f"calls{r['micro']}"] = f"{sum(r['calls'].values()) // 8:,}"
        e[f"bubble{r['micro']}"] = f"{100 * r['bubble']:.0f}"
        e.setdefault("_rows", []).append(r)
    for e in micro.values():
        rows = e.pop("_rows")
        best = min(rows, key=lambda r: r["step_ms"])
        e["best_size"] = best["micro"]
        e["best_ms"] = f"{best['step_ms']:.0f}"
        e["gain"] = f"{rows[0]['step_ms'] / best['step_ms']:.1f}"
    # The best any layout with a pipe reaches at some microbatch size, against the first table.
    rows5 = result("a100", CH, "05_microbatch_size")["rows"]
    table = {key(r["layout"]): r["step_ms"] for r in runs[SMALL]["rows"] if r["fits"]}
    tuned = min(rows5, key=lambda r: r["step_ms"])
    words = {1: "one sequence", 2: "two sequences", 4: "four sequences"}
    ordinal = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
               7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}

    def place(name, ms):  # where a time would stand among the rows of the first table
        return 1 + sum(1 for k, other in table.items() if k != name and other < ms)

    pure_ms = table["8 * 1 * 1"]
    if tuned["step_ms"] > pure_ms:
        verdict = (f"None of the tuned layouts catches plain data parallelism at {pure_ms:.0f} ms: "
                   f"the best is {key(tuned['layout'])} with {words[tuned['micro']]} in a "
                   f"microbatch, at {tuned['step_ms']:.0f} ms.")
    else:
        verdict = (f"The best of the tuned layouts, {key(tuned['layout'])} with "
                   f"{words[tuned['micro']]} in a microbatch, takes {tuned['step_ms']:.0f} ms and "
                   f"passes plain data parallelism at {pure_ms:.0f} ms.")
    moves = []
    for name in {key(r["layout"]) for r in rows5}:
        best5 = min((r for r in rows5 if key(r["layout"]) == name), key=lambda r: r["step_ms"])
        moves.append((place(name, table[name]) - place(name, best5["step_ms"]), name, best5))
    gain, name, best5 = max(moves, key=lambda t: t[0])
    if gain > 0:
        verdict += (f" But the order behind it changes. With {words[best5['micro']]} in a "
                    f"microbatch, {name} would stand {ordinal[place(name, best5['step_ms'])]} "
                    f"among the {len(table)} rows of the first table, where it stood "
                    f"{ordinal[place(name, table[name])]}.")
    micro["verdict"] = verdict
    v["micro"] = micro
    # The rows of script 05 with one sequence in a microbatch repeat four rows of script 03.
    pairs = [(key(r["layout"]), table[key(r["layout"])], r["step_ms"]) for r in rows5 if r["micro"] == 1]
    worst = max(pairs, key=lambda t: abs(t[2] / t[1] - 1))
    gap = 100 * abs(worst[2] / worst[1] - 1)
    spreads = [(100 * (r["steps_ms"][-1] - r["steps_ms"][0]) / r["step_ms"], r, tag)
               for tag, name in (("the model that fits", SMALL), ("the larger model", LARGE))
               for r in runs[name]["rows"] if r["fits"]]
    calm, wild = min(spreads, key=lambda t: t[0]), max(spreads, key=lambda t: t[0])
    v["repeat"] = {"sentence": (
        f"The two runs agree to within {gap:.0f}%: the largest difference is for {worst[0]}, "
        f"{worst[1]:.0f} ms in one run and {worst[2]:.0f} ms in the other. Inside a single run "
        f"the steadiest row is {key(calm[1]['layout'])} for {calm[2]}, whose {layouts3['steps']} "
        f"timed steps lie within {calm[0]:.1f}% of each other, and the least steady is "
        f"{key(wild[1]['layout'])} for {wild[2]}, whose steps range from "
        f"{wild[1]['steps_ms'][0]:.0f} to {wild[1]['steps_ms'][-1]:.0f} ms.")}
    host = result("a100", CH, "06_busy_host")
    v["busy"] = {"cores": host["cores"]}
    for r in host["rows"]:
        ratio = r["busy_ms"] / r["quiet_ms"]
        v["busy"]["l" + "".join(str(n) for n in r["layout"])] = {
            "quiet": f"{r['quiet_ms']:.0f}", "busy": f"{r['busy_ms']:.0f}", "times": f"{ratio:.1f}",
            "messages": f"{r['messages']:,}",
            "change": f"{100 * (ratio - 1):.0f}% longer" if ratio >= 1.005
            else "no longer" if ratio > 0.995 else f"{100 * (1 - ratio):.0f}% less"}
    return {"c12": v}
