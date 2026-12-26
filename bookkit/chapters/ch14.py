"""Chapter 14, "Is it scaling?": figures, animations, code panels, outputs and numbers."""

from __future__ import annotations

from html import escape

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "14-scaling-efficiency"
RUNS = ["healthy", "slow loader on every GPU", "one slow GPU"]
PARTS = [("data", "f-box dark", "getting the batch"),
         ("forward and backward", "f-cell", "forward and backward"),
         ("waiting", "f-cell waste", "waiting for another GPU"),
         ("all-reduce", "f-cell hot", "all-reduce"),
         ("optimizer", "f-cell mask", "optimizer")]


# drawing helpers

def rich(f: Fig, x, y, parts, anchor="start", cls="f-lbl small"):
    """One line of text in which dimension letters keep their colour. parts: str or (letter,)."""
    spans = []
    for part in parts:
        if isinstance(part, tuple):
            spans.append(f'<tspan class="f-dim d{part[0]}">{part[0]}</tspan>')
        else:
            spans.append(escape(part))
    f.o.append(f'<text x="{x:g}" y="{y:g}" class="{cls}" text-anchor="{anchor}" '
               f'xml:space="preserve">{"".join(spans)}</text>')


def seg(f: Fig, x, y, w, h, cls):
    """A filled segment of a bar with an ink outline."""
    f.rect(x, y, w, h, cls)
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.2"/>')


def dashed(f: Fig, x1, y1, x2, y2):
    f.o.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="f-wire" '
               'stroke-dasharray="5 4"/>')


def legend(f: Fig, x0, y, columns=(0, 190, 410), row=24):
    """The five parts of a step as swatches, three to a row."""
    for k, (_, cls, label) in enumerate(PARTS):
        f.swatch(x0 + columns[k % 3], y + row * (k // 3), cls, label)


def by_mode(scaling: dict, mode: str) -> list[dict]:
    return [r for r in scaling["rows"] if r["mode"] == mode]


# figures

def flops_figure(one: dict) -> Fig:
    """Where the arithmetic of one token goes, to scale, and how a training step triples it."""
    c, S = one["config"], one["tokens"]
    D, F, L, V = c["width"], c["mlp"], c["layers"], c["vocab"]
    parts = [("feed-forward", L * 6 * D * F, ["6 * ", ("L",), " * ", ("D",), " * F"], "f-cell"),
             ("attention matrices", L * 8 * D * D, ["8 * ", ("L",), " * ", ("D",), " * ", ("D",)],
              "f-cell mask"),
             ("output layer", 2 * V * D, ["2 * ", ("V",), " * ", ("D",)], "f-cell"),
             ("attention scores", L * 4 * S * D, ["4 * ", ("L",), " * ", ("S",), " * ", ("D",)],
              "f-cell mask")]
    forward = sum(p[1] for p in parts)
    f = Fig(720, 312, "The floating-point operations one token costs, to scale")
    x0, w, y = 20, 680, 46
    f.tag(x0, 8, "forward pass, one token")
    f.text(x0 + w, 22, f"{forward / 1e6:.0f} million operations", "f-lbl small", "end")
    x = x0
    for i, (name, value, formula, cls) in enumerate(parts):
        width = w * value / forward
        seg(f, x, y, width, 44, cls)
        mid = x + width / 2
        if width > 150:
            f.text(mid, y + 19, name, "f-lbl small", "middle")
            f.text(mid, y + 36, f"{100 * value / forward:.0f} %", "f-tick strong", "middle")
            rich(f, mid, y + 64, formula, "middle")
        else:  # too narrow for its label: hang the label below, on a leader line
            drop = 92 if i % 2 == 0 else 134
            f.line(mid, y + 44, mid, y + drop - 14, "f-gridline")
            anchor, lx = ("end", mid + 40) if i == len(parts) - 1 else ("middle", mid)
            f.text(lx, y + drop, f"{name}, {100 * value / forward:.0f} %", "f-lbl small", anchor)
            rich(f, lx, y + drop + 18, formula, anchor)
        x += width
    y2 = 234
    f.tag(x0, y2 - 30, "training step, one token")
    seg(f, x0, y2, w / 3, 34, "f-cell")
    f.text(x0 + w / 6, y2 + 22, "forward", "f-lbl small", "middle")
    seg(f, x0 + w / 3, y2, 2 * w / 3, 34, "f-cell hot")
    f.text(x0 + 2 * w / 3, y2 + 22, "backward: about twice the forward pass", "f-lbl small", "middle")
    f.text(x0, y2 + 60, f"3 * {forward / 1e6:.0f} million = {3 * forward / 1e9:.2f} billion "
           "operations for every token trained on", "f-lbl small mute")
    return f


def mfu_figure(one: dict) -> Fig:
    """Useful arithmetic against what the GPU can deliver, both number formats to one scale."""
    rows = one["rows"]
    top = max(r["peak_tflops"] for r in rows.values())
    f = Fig(720, 214, "Model FLOPs utilisation in 16-bit and 32-bit numbers")
    x0, w = 150, 540
    for i, (name, r) in enumerate(rows.items()):
        y = 36 + i * 76
        f.text(x0 - 12, y + 20, f"{name} numbers", "f-lbl small", "end")
        f.text(x0 - 12, y + 38, f"MFU {100 * r['mfu']:.0f} %", "f-tick strong", "end")
        full, used = w * r["peak_tflops"] / top, w * r["used_tflops"] / top
        seg(f, x0, y, full, 44, "f-cell")
        seg(f, x0, y, used, 44, "f-cell hot")
        f.text(x0 + full + 6 if full < 200 else x0 + full, y - 8 if full >= 200 else y + 27,
               f"the GPU can deliver {r['peak_tflops']:.0f} TFLOP/s", "f-lbl small",
               "start" if full < 200 else "end")
        if used > 200:
            f.text(x0 + used / 2, y + 27, f"the step uses {r['used_tflops']:.0f}", "f-lbl small",
                   "middle")
        else:
            f.text(x0 + full + 6, y + 9, f"the step uses {r['used_tflops']:.0f}", "f-lbl small")
    f.text(x0, 200, "one scale for both bars: the 32-bit bar is short because the GPU is slow in "
           "that format", "f-lbl small mute")
    return f


def speedup_chart(scaling: dict) -> Fig:
    """Speed-up against the number of GPUs: ideal, weak and strong."""
    strong, weak = by_mode(scaling, "strong"), by_mode(scaling, "weak")
    gpus = [r["gpus"] for r in strong]
    f, (x0, x1, y0, y1) = charts._frame("Speed-up in strong and weak scaling", "speed-up over one GPU",
                                        "GPUs", gpus[-1], h=340)
    xs = {g: x0 + 30 + (x1 - x0 - 150) * (g - 1) / (gpus[-1] - 1) for g in gpus}
    ys = lambda v: y0 - (y0 - y1) * v / gpus[-1]  # noqa: E731
    for g in gpus:
        f.text(xs[g], y0 + 18, str(g), "f-tick", "middle")
    dashed(f, xs[1], ys(1), xs[gpus[-1]], ys(gpus[-1]))
    f.text(xs[gpus[-1]] + 10, ys(gpus[-1]) - 6, f"ideal: {gpus[-1]}", "f-tick")
    for rows, cls, name, dy in ((weak, "a", "weak", 14), (strong, "b", "strong", 4)):
        pts = " ".join(f"{xs[r['gpus']]:.1f},{ys(r['speedup']):.1f}" for r in rows)
        f.o.append(f'<polyline points="{pts}" class="f-series {cls}"/>')
        for r in rows:
            f.o.append(f'<circle cx="{xs[r["gpus"]]:.1f}" cy="{ys(r["speedup"]):.1f}" r="4" '
                       f'class="f-dot {cls}"/>')
        last = rows[-1]
        f.text(xs[last["gpus"]] + 10, ys(last["speedup"]) + dy, f"{name}: {last['speedup']:.2f}",
               "f-tick strong")
    return f


def stack_figure(scaling: dict) -> Fig:
    """The strong-scaling step at each GPU count, split into its three parts, to scale."""
    rows = by_mode(scaling, "strong")
    t1 = rows[0]["step"]
    f = Fig(720, 86 + 54 * len(rows), "What the strong-scaling step is made of at each GPU count")
    x0, w = 96, 600
    for i, r in enumerate(rows):
        y = 20 + i * 54
        f.text(x0 - 12, y + 16, f"{r['gpus']} GPU" + ("s" if r["gpus"] > 1 else ""), "f-lbl small",
               "end")
        f.text(x0 - 12, y + 32, f"{r['step'] * 1000:.0f} ms", "f-tick strong", "end")
        x = x0
        for key, cls in (("forward_backward", "f-cell"), ("all_reduce", "f-cell hot"),
                         ("update", "f-cell mask")):
            width = w * r[key] / t1
            seg(f, x, y, width, 34, cls)
            x += width
        if r["gpus"] > 1:  # where the step would end if every part had shrunk
            ideal = x0 + w / r["gpus"]
            dashed(f, ideal, y - 6, ideal, y + 40)
    y = 30 + 54 * len(rows)
    f.swatch(x0, y, "f-cell", "forward and backward")
    f.swatch(x0 + 190, y, "f-cell hot", "all-reduce")
    f.swatch(x0 + 300, y, "f-cell mask", "optimizer")
    dashed(f, x0 + 404, y - 12, x0 + 404, y + 6)
    f.text(x0 + 414, y + 1, "one GPU's time / GPUs", "f-lbl small")
    f.text(x0, y + 32, "The white part shrinks as GPUs are added. The other two do not.",
           "f-lbl small mute")
    return f


def modes_frame(scaling: dict, i: int) -> Fig:
    """Frame i of the two-ways-to-scale animation: the batch on each GPU and the measured rate."""
    f = Fig(720, 344, "Strong and weak scaling side by side")
    top = max(r["gpus"] for r in scaling["rows"])
    for mode, px, title in (("strong", 20, "strong: one batch, cut up"),
                            ("weak", 380, "weak: a full batch for every GPU")):
        rows = by_mode(scaling, mode)
        r = rows[i]
        g = r["gpus"]
        f.tag(px, 8, title)
        slot = 320 / top
        cell = min(slot - 6, 34)
        for k in range(top):
            x = px + k * slot
            active = k < g
            f.rect(x, 150, cell, 30, "f-chip" if active else "f-chip ghost")
            f.text(x + cell / 2, 170, str(k), "f-lbl small" if active else "f-lbl small mute", "middle")
            if active:  # this GPU's share of the batch, to scale: full height is 64 sequences
                h = 96 * r["sequences_per_gpu"] / scaling["sequences"]
                f.rect(x, 142 - h, cell, h, "f-cell cached")
                f.o.append(f'<rect x="{x:g}" y="{142 - h:g}" width="{cell:g}" height="{h:g}" '
                           'fill="none" stroke="var(--ink)" stroke-width="1"/>')
        rich(f, px, 206, [f"{r['sequences_per_gpu']} sequences on each GPU, "
                          f"{r['sequences_per_gpu'] * g} in the step"])
        # measured tokens per second, against the ideal of g times one GPU
        unit = 320 / top / rows[0]["tokens_per_s"]
        f.rect(px, 230, unit * rows[0]["tokens_per_s"] * g, 26, "f-chip ghost")
        seg(f, px, 230, unit * r["tokens_per_s"], 26, "f-cell hot")
        f.text(px, 280, f"{r['tokens_per_s'] / 1000:.0f} thousand tokens per second", "f-lbl small")
        f.text(px, 300, f"speed-up {r['speedup']:.2f} of {g}, efficiency {100 * r['efficiency']:.0f} %",
               "f-tick strong")
    f.line(360, 8, 360, 310, "f-gridline")
    f.text(20, 334, "tinted blocks: sequences on a GPU. marigold bar: measured rate. "
           "dashed outline: the ideal rate.", "f-lbl small mute")
    return f


def parts_figure(where: dict) -> Fig:
    """The step of the three runs, split into five parts, to one scale."""
    rows = where["rows"]
    longest = max(r["step_ms"] for r in rows)
    f = Fig(720, 116 + 62 * len(rows), "Where the time of a step goes in three runs")
    x0, w = 20, 680
    for i, r in enumerate(rows):
        y = 34 + i * 62
        f.text(x0, y - 8, f"{r['run']}: {r['step_ms']:.0f} ms a step, "
               f"{r['tokens_per_s'] / 1000:.0f} thousand tokens per second", "f-lbl small")
        x = x0
        for key, cls, _ in PARTS:
            width = w * r[key] / longest
            seg(f, x, y, width, 30, cls)
            if width > 44 and cls != "f-box dark":
                f.text(x + width / 2, y + 20, f"{r[key]:.0f}", "f-tick strong", "middle")
            x += width
    y = 44 + 62 * len(rows)
    legend(f, x0, y)
    f.text(x0, y + 54, "numbers in the bars are milliseconds, averaged over the GPUs",
           "f-lbl small mute")
    return f


def wait_frame(where: dict, i: int) -> Fig:
    """Frame i of one step on four GPUs, one of them slow. Widths follow the measured run."""
    r = next(x for x in where["rows"] if x["run"] == "one slow GPU")
    h = next(x for x in where["rows"] if x["run"] == "healthy")
    slow = where["slow_ms"]
    data, work, comm, opt = r["data"], h["forward and backward"], r["all-reduce"], r["optimizer"]
    total = data + work + slow + comm + opt
    f = Fig(720, 296, "One step on four GPUs when one of them is slow")
    x0, w, n = 84, 610, 4
    px = lambda ms: w * ms / total  # noqa: E731
    f.text(x0, 18, "time", "f-tick")
    f.wire([(x0 + 36, 14), (x0 + 120, 14)])
    for k in range(n):
        y = 34 + k * 46
        late = slow if k == n - 1 else 0
        f.text(x0 - 12, y + 21, f"GPU {k}", "f-lbl small", "end")
        f.rect(x0, y, w, 32, "f-chip ghost")
        x = x0
        if i >= 1:
            seg(f, x, y, px(data), 32, "f-box dark")
        x += px(data)
        if i >= 2:
            seg(f, x, y, px(work), 32, "f-cell")
        if i >= 3 and late:
            seg(f, x + px(work), y, px(late), 32, "f-cell")
            f.text(x + px(work) + px(late) / 2, y + 21, "still busy", "f-lbl small", "middle")
        if i >= 3 and not late:
            seg(f, x + px(work), y, px(slow), 32, "f-cell waste")
            f.text(x + px(work) + px(slow) / 2, y + 21, "waiting", "f-lbl small", "middle")
        x += px(work) + px(slow)
        if i >= 4:
            seg(f, x, y, px(comm), 32, "f-cell hot")
        x += px(comm)
        if i >= 5:
            seg(f, x, y, px(opt), 32, "f-cell mask")
    y = 34 + n * 46 + 14
    legend(f, x0, y)
    f.text(x0, y + 52, f"widths follow the measured run in which GPU {n - 1} is held back "
           f"{slow} ms in every step", "f-lbl small mute")
    return f


WAIT_CAPTIONS = [
    "A step begins. All four GPUs start at the same moment.",
    "Each GPU fetches its share of the batch.",
    "Forward and backward: each GPU computes the gradient of its share.",
    "Three GPUs are ready. The fourth is slower, and the others can only wait for it.",
    "Now the all-reduce runs, on all four at once. It could not start before the last was ready.",
    "Every GPU applies the same update. The step lasted as long as its slowest GPU needed.",
]


def tracks_figure(prof: dict) -> Fig:
    """What GPU 0 was doing during three steps, read from the profiler, both forms to one scale."""
    rows = prof["rows"]
    end = max(t[-1][1] for r in rows.values() for t in (r["comm_track"], r["compute_track"]))
    f = Fig(720, 300, "Compute and communication on GPU 0 during three steps, from the profiler")
    x0, w = 130, 570
    px = lambda ms: w * ms / end  # noqa: E731
    titles = {"by hand": "written by hand", "library": "library wrapper"}
    for i, (name, r) in enumerate(rows.items()):
        y = 34 + i * 116
        f.tag(20, y - 26, titles[name])
        f.text(x0 + w, y - 12, f"{100 * r['both_ms'] / r['comm_ms']:.0f} % of the communication "
               "overlaps with compute", "f-lbl small", "end")
        for j, (track, cls, label) in enumerate(((r["compute_track"], "f-cell", "computing"),
                                                 (r["comm_track"], "f-cell hot", "communicating"))):
            ty = y + j * 30
            f.text(x0 - 10, ty + 17, label, "f-lbl small", "end")
            f.rect(x0, ty, w, 24, "f-chip ghost")
            for a, b in track:
                f.rect(x0 + px(a), ty, max(px(b - a), 0.8), 24, cls)
                if cls == "f-cell":
                    f.o[-1] = f.o[-1].replace('class="f-cell"', 'class="f-box dark"')
    y = 34 + 2 * 116 - 24
    f.line(x0, y, x0 + w, y, "f-axis")
    for ms in range(0, int(end) + 1, 50):
        f.line(x0 + px(ms), y, x0 + px(ms), y + 5, "f-axis")
        f.text(x0 + px(ms), y + 18, f"{ms}", "f-tick", "middle")
    f.text(x0 + w, y + 36, "milliseconds since the profiler started", "f-tick", "end")
    return f


def loss_chart(same: dict) -> Fig:
    """Three loss curves: one GPU, many GPUs, and many GPUs with the data bug."""
    one, many, bug = same["one"], same["many"], same["bug"]
    top = charts.nice_max(max(one + bug))
    f, (x0, x1, y0, y1) = charts._frame("Loss of one GPU, several GPUs, and a run with a bug",
                                        "loss", "training step", top, h=340)
    n = len(one)
    xs = [x0 + 20 + (x1 - x0 - 40) * k / (n - 1) for k in range(n)]
    ys = lambda v: y0 - (y0 - y1) * v / top  # noqa: E731
    for k in range(0, n + 1, 10):
        step = max(k, 1)
        f.text(xs[step - 1], y0 + 18, str(step), "f-tick", "middle")
    for values, cls in ((bug, "b"), (one, "a")):
        pts = " ".join(f"{x:.1f},{ys(v):.1f}" for x, v in zip(xs, values, strict=True))
        f.o.append(f'<polyline points="{pts}" class="f-series {cls}"/>')
    for x, v in list(zip(xs, many, strict=True))[::3]:
        f.o.append(f'<circle cx="{x:.1f}" cy="{ys(v):.1f}" r="4.5" class="f-dot a"/>')
    lx, ly = x0 + 40, y0 - 48  # the legend sits in the empty band under the curves
    f.o.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 30}" y2="{ly - 4}" class="f-series a"/>')
    f.text(lx + 38, ly, "1 GPU, whole batch", "f-tick strong")
    f.o.append(f'<circle cx="{lx + 15}" cy="{ly + 14}" r="4.5" class="f-dot a"/>')
    f.text(lx + 38, ly + 18, f"{same['gpus']} GPUs, each its own slice", "f-tick strong")
    f.o.append(f'<line x1="{lx}" y1="{ly + 32}" x2="{lx + 30}" y2="{ly + 32}" class="f-series b"/>')
    f.text(lx + 38, ly + 36, f"{same['gpus']} GPUs, all reading one slice", "f-tick strong")
    return f


def figures(result) -> dict:
    one = result("a100", CH, "01_mfu_one_gpu")
    scaling = result("a100", CH, "02_scaling")
    where = result("a100", CH, "03_where_time_goes")
    prof = result("a100", CH, "04_profile_overlap")
    same = result("a100", CH, "05_same_answer")
    return {
        "c14_flops": flops_figure(one),
        "c14_mfu": mfu_figure(one),
        "c14_speedup": speedup_chart(scaling),
        "c14_stack": stack_figure(scaling),
        "c14_parts": parts_figure(where),
        "c14_tracks": tracks_figure(prof),
        "c14_loss": loss_chart(same),
        "c14_step": flow("One step, with the clock read five times", [
            ("Get the batch", "clock t0 before, t1 after"),
            ("Forward and backward", "t2: this GPU's gradient is ready"),
            ("All-reduce", "t3: every GPU has the average"),
            ("Optimizer step", "t4: the weights are updated"),
            ("Keep the five readings", "only after the warm-up steps")]),
    }


def animations(result) -> dict:
    scaling = result("a100", CH, "02_scaling")
    where = result("a100", CH, "03_where_time_goes")
    counts = [r["gpus"] for r in by_mode(scaling, "strong")]
    return {
        "c14_modes": [(modes_frame(scaling, i),
                       f"{g} GPU{'s' if g > 1 else ''}: the strong batch is cut into {g}, "
                       f"the weak job is {g} times the size."
                       if g > 1 else "1 GPU: both jobs are the same job.")
                      for i, g in enumerate(counts)],
        "c14_wait": [(wait_frame(where, i), WAIT_CAPTIONS[i]) for i in range(6)],
    }


PANELS = {
    "c14_step": ("c14_step", "code/14-scaling-efficiency/03_where_time_goes.py",
                 ("t0 = now()", "stamps.append("),
                 {1: ["t0 = now()", "time.sleep(slow_loader_ms", "ids = random_batch", "t1 = now()"],
                  2: ["torch.autocast", "loss = loss_fn", "loss.backward()", "if rank == world - 1",
                      "torch.cuda.synchronize()  # or the pause", "time.sleep(slow_gpu_ms",
                      "t2 = now()"],
                  3: ["dist.all_reduce(flat)", "flat /= world", "t3 = now()"],
                  4: ["optimizer.step()", "flat.zero_()", "t4 = now()"],
                  5: ["if step >= 0", "stamps.append("]},
                 "code-wide"),
}

LISTINGS = {
    "c14_flops": ("code/14-scaling-efficiency/flops.py", "forward_flops_per_token"),
    "c14_measure": ("code/14-scaling-efficiency/01_mfu_one_gpu.py", "measure"),
    "c14_scaling_step": ("code/14-scaling-efficiency/02_scaling.py",
                         ("# Keep every gradient in one long buffer", "seconds.append(")),
    "c14_split": ("code/14-scaling-efficiency/03_where_time_goes.py",
                  ("# The all-reduce cannot begin", "return (parts / world)")),
    "c14_laws": ("code/14-scaling-efficiency/scaling_laws.py",
                 ("def serial_fraction", "return g - serial")),
    "c14_overlap": ("code/14-scaling-efficiency/04_profile_overlap.py",
                    ("# Every piece of work the GPU ran", "talking, working = merge")),
}

TORCHRUN = "uv run torchrun --nproc_per_node=8 code/14-scaling-efficiency/"
OUTPUTS = {
    "c14_mfu": ("a100", CH, "01_mfu_one_gpu"),
    "c14_scaling": ("a100", CH, "02_scaling", ("strong scaling", "however many"),
                    TORCHRUN + "02_scaling.py"),
    "c14_where": ("a100", CH, "03_where_time_goes", ("healthy", "optimizer"),
                  TORCHRUN + "03_where_time_goes.py"),
    "c14_profile": ("a100", CH, "04_profile_overlap", ("by hand", "of the communication"),
                    TORCHRUN + "04_profile_overlap.py"),
    "c14_same": ("a100", CH, "05_same_answer", ("loss after step", "largest gap"),
                 TORCHRUN + "05_same_answer.py"),
}


def variables(result) -> dict:
    one = result("a100", CH, "01_mfu_one_gpu")
    spark = result("spark", CH, "01_mfu_one_gpu")
    scaling = result("a100", CH, "02_scaling")
    where = result("a100", CH, "03_where_time_goes")
    prof = result("a100", CH, "04_profile_overlap")
    same = result("a100", CH, "05_same_answer")
    c = one["config"]
    fwd = one["flops_per_token"] / 3

    def single(r: dict) -> dict:
        out = {"cold": f"{r['cold']:,.0f}", "no_wait": f"{r['no_wait']:,.0f}",
               "no_wait_times": f"{r['no_wait'] / r['rows']['16-bit']['tokens_per_s']:.0f}",
               "cold_pct": f"{100 * (1 - r['cold'] / r['rows']['16-bit']['tokens_per_s']):.0f}"}
        for name, key in (("16-bit", "bf16"), ("32-bit", "fp32")):
            x = r["rows"][name]
            out[key] = {"rate": f"{x['tokens_per_s']:,.0f}", "used": f"{x['used_tflops']:.0f}",
                        "peak": f"{x['peak_tflops']:.0f}", "mfu": f"{100 * x['mfu']:.0f}",
                        "step_ms": f"{sorted(x['step_ms'])[len(x['step_ms']) // 2]:.0f}",
                        "fastest": f"{min(x['step_ms']):.1f}", "slowest": f"{max(x['step_ms']):.1f}"}
        out["speed_ratio"] = (f"{r['rows']['16-bit']['tokens_per_s'] / r['rows']['32-bit']['tokens_per_s']:.0f}")
        return out

    def scale_row(r: dict) -> dict:
        return {"step_ms": f"{r['step'] * 1000:.0f}", "rate": f"{r['tokens_per_s']:,.0f}",
                "speedup": f"{r['speedup']:.2f}", "eff": f"{100 * r['efficiency']:.0f}",
                "mfu": f"{100 * r['mfu']:.0f}", "all_reduce_ms": f"{r['all_reduce'] * 1000:.1f}",
                "update_ms": f"{r['update'] * 1000:.1f}",
                "fb_ms": f"{r['forward_backward'] * 1000:.0f}",
                "fixed_ms": f"{(r['all_reduce'] + r['update']) * 1000:.0f}",
                "fixed_pct": f"{100 * (r['all_reduce'] + r['update']) / r['step']:.0f}",
                "per_gpu": r["sequences_per_gpu"], "batch": r["sequences_per_gpu"] * r["gpus"],
                "serial": f"{100 * r['serial']:.1f}" if r.get("serial") is not None else "",
                "predicted": f"{r['predicted']:.2f}" if "predicted" in r else "",
                "ideal_ms": f"{by_mode(scaling, r['mode'])[0]['step'] * 1000 / r['gpus']:.0f}"}

    strong, weak = by_mode(scaling, "strong"), by_mode(scaling, "weak")
    top, wtop = strong[-1], weak[-1]
    serial2 = strong[1]["serial"]
    weak_serial = (wtop["gpus"] - wtop["speedup"]) / (wtop["gpus"] - 1)
    g, fb1, fbg = top["gpus"], strong[0]["forward_backward"], top["forward_backward"]
    fb_fixed = (g * fbg - fb1) / (g - 1)  # the part of forward and backward that does not divide
    runs = {}
    for r, key in zip(where["rows"], ("healthy", "loader", "slow"), strict=True):
        runs[key] = {"step_ms": f"{r['step_ms']:.0f}", "rate": f"{r['tokens_per_s']:,.0f}",
                     **{name.split()[0].replace("-", "_"): f"{r[name]:.1f}" for name, _, _ in PARTS},
                     **{name.split()[0].replace("-", "_") + "_pct": f"{100 * r[name] / r['step_ms']:.0f}"
                        for name, _, _ in PARTS}}
    healthy, slow = where["rows"][0], where["rows"][2]
    hand, lib = prof["rows"]["by hand"], prof["rows"]["library"]
    serials = [r["serial"] for r in strong[1:]]
    # The text tells a story about these runs. Stop the build if a rerun no longer supports it.
    claims = {
        "the all-reduce is the smallest of the three fixed costs":
            top["all_reduce"] < min(top["update"], fb_fixed),
        "the serial fraction stays level as GPUs are added": max(serials) - min(serials) < 0.02,
        "the 2-GPU run forecasts the largest run within a few per cent":
            abs(top["predicted"] - top["speedup"]) < 0.05 * top["speedup"],
        "weak scaling is far more efficient than strong": wtop["efficiency"] > top["efficiency"] + 0.2,
        "32-bit has the higher MFU and the lower speed":
            one["rows"]["32-bit"]["mfu"] > one["rows"]["16-bit"]["mfu"] + 0.2
            and spark["rows"]["32-bit"]["mfu"] > spark["rows"]["16-bit"]["mfu"],
        "reading the clock without waiting flatters":
            one["no_wait"] > 1.5 * one["rows"]["16-bit"]["tokens_per_s"],
        "the hand-written step has no overlap and the library's has a lot":
            hand["both_ms"] < 0.05 * hand["comm_ms"] and lib["both_ms"] > 0.5 * lib["comm_ms"],
        "overlapping changes the step by little": abs(hand["step_ms"] - lib["step_ms"]) < 5,
        "the library communicates for longer": lib["comm_ms"] > 1.3 * hand["comm_ms"],
        "the run with the bug ends below the correct run": same["bug"][-1] < same["one"][-1] - 0.2,
        "the correct run matches one GPU": same["gap"] < 1e-2,
        "one slow GPU costs about as much as eight slow loaders":
            abs(slow["tokens_per_s"] / where["rows"][1]["tokens_per_s"] - 1) < 0.05,
        "seven GPUs wait for the slow one":
            abs(slow["waiting"] - where["slow_ms"] * (where["gpus"] - 1) / where["gpus"]) < 5,
    }
    broken = [claim for claim, holds in claims.items() if not holds]
    if broken:
        raise SystemExit(f"chapter 14: the results no longer support the text: {broken}")
    return {"c14": {
        "params_m": f"{one['parameters'] / 1e6:.0f}", "sequences": one["sequences"],
        "tokens": one["tokens"], "tokens_per_step": f"{one['sequences'] * one['tokens']:,}",
        "width": f"{c['width']:,}", "layers": c["layers"], "mlp": f"{c['mlp']:,}",
        "vocab": f"{c['vocab']:,}",
        "forward_m": f"{fwd / 1e6:.0f}", "train_g": f"{one['flops_per_token'] / 1e9:.2f}",
        "rule_g": f"{6 * one['parameters'] / 1e9:.2f}",
        "step_tflop": f"{one['flops_per_token'] * one['sequences'] * one['tokens'] / 1e12:.0f}",
        "a100": single(one), "spark": single(spark),
        "gpus": top["gpus"],
        "strong": {f"g{r['gpus']}": scale_row(r) for r in strong},
        "weak": {f"g{r['gpus']}": scale_row(r) for r in weak},
        "serial_pct": f"{100 * serial2:.1f}", "ceiling": f"{1 / serial2:.1f}",
        "serial_ms": f"{serial2 * strong[0]['step'] * 1000:.0f}",
        "one_gpu_fixed_ms": f"{(strong[0]['all_reduce'] + strong[0]['update']) * 1000:.0f}",
        "fb_ideal_ms": f"{fb1 * 1000 / g:.0f}", "fb_fixed_ms": f"{fb_fixed * 1000:.0f}",
        "fixed_total_ms": f"{(fb_fixed + top['all_reduce'] + top['update']) * 1000:.0f}",
        "weak_serial_pct": f"{100 * weak_serial:.1f}",
        "weak_batch": wtop["sequences_per_gpu"] * wtop["gpus"],
        "lost_gpus": f"{top['gpus'] - top['speedup']:.1f}",
        "runs": runs, "slow_ms": where["slow_ms"], "where_per_gpu": where["sequences"] // where["gpus"],
        "wait_expected": f"{where['slow_ms'] * (where['gpus'] - 1) / where['gpus']:.0f}",
        "slow_extra_ms": f"{slow['step_ms'] - healthy['step_ms']:.0f}",
        "prof": {"hand_step": f"{hand['step_ms']:.1f}", "lib_step": f"{lib['step_ms']:.1f}",
                 "hand_comm": f"{hand['comm_ms']:.1f}", "lib_comm": f"{lib['comm_ms']:.1f}",
                 "hand_both_pct": f"{100 * hand['both_ms'] / hand['comm_ms']:.0f}",
                 "lib_both_pct": f"{100 * lib['both_ms'] / lib['comm_ms']:.0f}",
                 "hand_calls": hand["all_reduces"], "lib_calls": lib["all_reduces"],
                 "hand_compute": f"{hand['compute_ms']:.0f}", "lib_compute": f"{lib['compute_ms']:.0f}",
                 "comm_ratio": f"{lib['comm_ms'] / hand['comm_ms']:.1f}",
                 "diff_phrase": f"{abs(hand['step_ms'] - lib['step_ms']):.1f} ms "
                                + ("shorter" if lib["step_ms"] < hand["step_ms"] else "longer")},
        "same": {"gap": f"{same['gap']:.6f}", "bug_gap": f"{same['bug_gap']:.2f}",
                 "gpus": same["gpus"], "sequences": same["sequences"], "tokens": same["tokens"],
                 "steps": len(same["one"]), "first": f"{same['one'][0]:.2f}",
                 "last": f"{same['one'][-1]:.2f}", "bug_last": f"{same['bug'][-1]:.2f}",
                 "per_gpu": same["sequences"] // same["gpus"]},
    }}
