"""Chapter 9, pipeline parallelism: figures, animations, code panels and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "09-pipeline-parallelism"
GB, MB = 2**30, 2**20
NETWORK_M = 8  # the microbatch count used when a whole step's messages are added up
NAMES = {"naive": "one at a time", "fill-drain": "fill and drain", "1f1b": "1F1B"}


# The split model

def split_figure(m: dict) -> Fig:
    """The layers of the model in a row, cut into one group per GPU. Only the marigold squares
    cross a cut."""
    G, blocks = m["gpus"], m["blocks"]
    each = blocks // G
    cw, ch, gap, x0, y0 = 22, 34, 62, 18, 62
    labels = ["E"] + [str(i) for i in range(1, blocks + 1)] + ["H"]
    starts = [0] + [1 + s * each for s in range(1, G)] + [len(labels)]
    width = x0 * 2 + len(labels) * cw + (G - 1) * gap
    f = Fig(width, 196, "A model split by depth over several GPUs")
    x = x0
    for s in range(G):
        n = starts[s + 1] - starts[s]
        f.rect(x - 6, y0 - 30, n * cw + 12, ch + 64, "f-box soft")
        f.text(x + n * cw / 2, y0 - 10, f"GPU {s}", "f-lbl head", "middle")
        for k in range(n):
            f.rect(x + k * cw, y0, cw, ch, "f-cell")
            f.text(x + k * cw + cw / 2, y0 + ch / 2 + 4, labels[starts[s] + k], "f-tick strong", "middle")
        f.o.append(f'<rect x="{x:g}" y="{y0}" width="{n * cw:g}" height="{ch}" fill="none" '
                   'stroke="var(--ink)" stroke-width="1.4"/>')
        f.text(x + n * cw / 2, y0 + ch + 22, f"{m['parameters_per_gpu'][s] / 1e6:.0f} M weights",
               "f-lbl small", "middle")
        end = x + n * cw + 6
        if s < G - 1:
            a, b = end, end + gap - 12
            f.wire([(a, y0 + 8), (b - 1, y0 + 8)])  # the activation goes forward
            f.wire([(b, y0 + ch - 8), (a + 1, y0 + ch - 8)])  # the gradient comes back
            for yy in (y0 + 8, y0 + ch - 8):
                f.rect((a + b) / 2 - 8, yy - 7, 14, 14, "f-cell hot")
                f.o.append(f'<rect x="{(a + b) / 2 - 8:g}" y="{yy - 7:g}" width="14" height="14" '
                           'fill="none" stroke="var(--ink)" stroke-width="1"/>')
        x += n * cw + gap
    f.swatch(x0, 178, "f-cell hot",
             "all that crosses a cut: one activation forward (upper arrow), one gradient back "
             f"(lower arrow), {m['boundary_bytes'] / MB:.0f} MB each")
    f.text(x0, 22, "E is the embedding, H the output head, 1 to "
           f"{blocks} the blocks. Each GPU holds the weights of its own layers only.",
           "f-lbl small mute")
    return f


# Timetables

def timetable_figure(rows: list[list[str]], label: str, *, upto: int | None = None,
                     cw: float = 28, held_slots: int = 0, hot_idle: bool = False,
                     note: str = "", split: bool = False) -> Fig:
    """A pipeline timetable: one row per GPU, one column per tick.

    upto: draw only the first `upto` ticks, for an animation frame.
    held_slots: if positive, draw to the right how many microbatches each GPU holds now.
    hot_idle: colour the idle cells marigold, for the figures that are about wasted time.
    """
    G, n = len(rows), len(rows[0])
    upto = n if upto is None else upto
    x0, y0, rh = 62, 34, 30
    grid_w = n * cw
    hx = x0 + grid_w + 28  # where the "held" squares start
    width = hx + held_slots * 15 + 34 if held_slots else x0 + grid_w + 16
    f = Fig(width, y0 + G * rh + (74 if note else 46), label)
    f.text(x0, 20, "time, one column per tick", "f-lbl small mute")
    f.wire([(x0 + 172, 16), (x0 + 214, 16)])
    if held_slots:
        f.text(hx, 20, "activations held", "f-lbl small mute")
    for s, row in enumerate(rows):
        y = y0 + s * rh
        f.text(x0 - 10, y + rh / 2 + 5, f"GPU {s}", "f-lbl small", "end")
        for t in range(upto):
            cell, x = row[t], x0 + t * cw
            if not cell:
                f.rect(x, y, cw, rh, "f-cell hot" if hot_idle else "f-cell waste")
            elif cell[0] == "F":
                f.rect(x, y, cw, rh, "f-cell")
                f.text(x + cw / 2, y + rh / 2 + 4, cell, "f-tick strong", "middle")
            elif cell[0] == "W":
                f.rect(x, y, cw, rh, "f-cell cached")
                f.text(x + cw / 2, y + rh / 2 + 4, cell, "f-tick strong", "middle")
            else:
                f.rect(x + 0.4, y + 0.4, cw - 0.8, rh - 0.8, "f-tag")
                f.text(x + cw / 2, y + rh / 2 + 4, cell, "f-badgelbl", "middle")
        if held_slots:
            held = sum({"F": 1, "B": -1}.get(c[:1], 0) for c in row[:upto])
            for k in range(held):
                f.rect(hx + k * 15, y + 9, 12, 12, "f-cell hot")
                f.o.append(f'<rect x="{hx + k * 15:g}" y="{y + 9:g}" width="12" height="12" '
                           'fill="none" stroke="var(--ink)" stroke-width="1"/>')
            f.text(hx + held_slots * 15 + 8, y + rh / 2 + 4, str(held), "f-tick strong")
    f.o.append(f'<rect x="{x0}" y="{y0}" width="{grid_w:g}" height="{G * rh}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.4"/>')
    ly = y0 + G * rh + 28
    f.swatch(x0, ly, "f-cell", "forward pass")
    if split:
        f.swatch(x0 + 125, ly, "f-tag", "b: gradient to pass on")
        f.swatch(x0 + 320, ly, "f-cell cached", "W: own weight gradients")
        f.swatch(x0 + 525, ly, "f-cell waste", "idle")
    else:
        f.swatch(x0 + 130, ly, "f-tag", "backward pass")
        f.swatch(x0 + 270, ly, "f-cell hot" if hot_idle else "f-cell waste", "idle")
    if held_slots:
        f.swatch(x0 + 340, ly, "f-cell hot", "one microbatch whose activations are in memory")
    if note:
        f.text(x0, ly + 28, note, "f-lbl small mute")
    return f


FRAMES = {
    "fill-drain": [
        (1, "Microbatch 0 enters GPU 0. The other GPUs have nothing to work on yet."),
        (4, "Microbatch 0 reaches the last GPU, with three more behind it. The line is full."),
        (8, "GPU 0 has finished all 8 forward passes. It holds every one of them and must wait."),
        (11, "The last forward pass ends. Every GPU now holds the activations of all 8 microbatches."),
        (12, "The drain begins. GPU 3 runs the first backward pass and frees one microbatch."),
        (15, "The gradient of microbatch 0 has travelled back to GPU 0, which starts to drain."),
        (19, "GPU 3 has nothing left to do. The rest of the backward passes move up the line."),
        (22, "The step is over after 22 ticks. Each GPU worked for 16 of them."),
    ],
    "1f1b": [
        (1, "Microbatch 0 enters GPU 0, exactly as before."),
        (4, "Microbatch 0 reaches the last GPU. GPU 0 has run 4 forward passes, and stops there."),
        (5, "GPU 3 runs the backward pass of microbatch 0 straight away and frees it."),
        (8, "The gradient of microbatch 0 reaches GPU 0. Its activations are freed: room for one more."),
        (9, "GPU 0 admits microbatch 4. From here every GPU alternates one forward, one backward."),
        (15, "GPU 0 runs its last forward pass. It has never held more than 4 microbatches."),
        (19, "Only backward passes are left, and the line drains."),
        (22, "The step is over after 22 ticks, the same as fill and drain, with half the peak memory on GPU 0."),
    ],
}


def schedule_frames(rows: list[list[str]], schedule: str) -> list[tuple[Fig, str]]:
    slots = max(sum(c.startswith("F") for c in row) for row in rows)
    return [(timetable_figure(rows, f"The {NAMES[schedule]} timetable after {t} ticks", upto=t,
                              held_slots=slots), caption) for t, caption in FRAMES[schedule]]


def two_lines(label, xlabels, first, second, ylabel, xlabel, fmt="{:.1f}") -> Fig:
    """A line chart of two series with a legend in the corner, for lines that run close together."""
    f = charts.line_chart(label, xlabels, [(*first, "a"), (*second, "b")], ylabel, xlabel,
                          end_labels=False)
    for k, ((name, values), cls) in enumerate(((first, "a"), (second, "b"))):
        x = 300 + k * 150
        f.o.append(f'<circle cx="{x}" cy="12" r="4" class="f-dot {cls}"/>')
        f.text(x + 10, 16, name, "f-tick strong")
        # the value of every point, above the upper line and below the lower one
        other = second[1] if k == 0 else first[1]
        ymax = charts.nice_max(max(max(first[1]), max(second[1])))
        for i, v in enumerate(values):
            px = 66 + 30 + i * (600 - 24 - 66 - 60) / (len(values) - 1)
            py = 264 - (264 - 34) * v / ymax
            if k == 1 and fmt.format(v) == fmt.format(other[i]):
                continue  # the two points coincide: one label is enough
            if v >= other[i]:
                f.text(px, py - 11, fmt.format(v), "f-tick", "middle")
            else:  # below the lower line, nudged to the side on which that line is higher
                slope = values[-1] - values[0]
                dx = 0 if abs(slope) < 0.05 * ymax else 10 if slope > 0 else -10
                down = 24 if py + 24 < 256 else 18  # stay clear of the axis underneath
                f.text(px + dx, py + down, fmt.format(v), "f-tick", "middle")
    return f


# The code panel

def step_flow() -> Fig:
    return flow("One training step of one stage", [
        ("Exchange messages", "hand over a result, collect an input"),
        ("Forward pass", "run my layers, keep the activations"),
        ("Backward pass", "use the activations, then free them"),
        ("Send the last gradient", "nothing more to collect")], loop=(1, 3))


# Everything the build collects

def _rows(result, schedule):
    return [r for r in result("a100", CH, "04_measure")["rows"] if r["schedule"] == schedule]


def figures(result) -> dict:
    t = result("a100", CH, "01_timetable")
    m = result("a100", CH, "04_measure")
    one = result("a100", CH, "02_one_gpu")
    beyond = result("a100", CH, "05_beyond_1f1b")
    G = m["gpus"]
    fd, ofob = _rows(result, "fill-drain"), _rows(result, "1f1b")
    Ms = [str(r["microbatches"]) for r in fd]
    tables = t["tables"]
    per_step = 2 * NETWORK_M * m["boundary_bytes"]
    return {
        "c09_split": split_figure(m),
        "c09_naive": timetable_figure(
            tables["naive"]["rows"], "One microbatch at a time: one GPU works, the others wait",
            cw=20,
            note=f"{t['microbatches']} batches take {tables['naive']['ticks']} ticks. "
                 f"In every column exactly one of the {G} GPUs is working."),
        "c09_bubble": timetable_figure(
            tables["fill-drain"]["rows"], "Fill and drain: the idle cells are the bubble",
            cw=40, hot_idle=True,
            note=f"{t['microbatches']} microbatches take {tables['fill-drain']['ticks']} ticks. "
                 f"Each GPU works for {2 * t['microbatches']} of them and waits for "
                 f"{tables['fill-drain']['ticks'] - 2 * t['microbatches']}."),
        "c09_step": step_flow(),
        "c09_interleaved": timetable_figure(
            beyond["example"], "Interleaved 1F1B: two slices of the model on each GPU", cw=34,
            note="4 microbatches, 2 slices per GPU. F0a is microbatch 0 in a GPU's first slice, "
                 "F0b in its second. A tick is now half as long."),
        "c09_zero_bubble": timetable_figure(
            beyond["split"][1]["rows"], "1F1B with the backward pass split in two", cw=25,
            split=True),
        "c09_idle": two_lines(
            "Idle share of the GPUs: formula and measurement", Ms,
            ("formula", [100 * r["idle_formula"] for r in fd]),
            ("measured", [100 * r["idle"] for r in fd]),
            "% of GPU time spent idle", "microbatches in a step, fill and drain", fmt="{:.0f}"),
        "c09_speedup": two_lines(
            "Speed-up over one GPU", Ms,
            ("limit", [r["limit"] for r in ofob]), ("measured", [r["speedup"] for r in ofob]),
            f"speed-up of {G} GPUs over one", "microbatches in a step, 1F1B", fmt="{:.2f}"),
        "c09_memory": two_lines(
            "Activations held on GPU 0 at the worst moment", Ms,
            ("fill and drain", [r["activations"][0] / GB for r in fd]),
            ("1F1B", [r["activations"][0] / GB for r in ofob]),
            "GB of activations on GPU 0", "microbatches in a step"),
        "c09_network": charts.bar_chart(
            "What crosses the network in one training step",
            ["one message", "one cut, whole step", "all the gradients"],
            [m["boundary_bytes"] / MB, per_step / MB, 4 * one["parameters"] / MB],
            "MB", f"pipeline messages with {NETWORK_M} microbatches, against the gradients of the whole model"),
    }


def animations(result) -> dict:
    t = result("a100", CH, "01_timetable")
    wide = t["wide"]
    if t["stages"] != 4 or wide["1f1b"]["ticks"] != 22:
        raise SystemExit("ch09: the animation captions are written for 4 stages and 8 microbatches")
    return {"c09_fill_drain": schedule_frames(wide["fill-drain"]["rows"], "fill-drain"),
            "c09_1f1b": schedule_frames(wide["1f1b"]["rows"], "1f1b")}


CODE = "code/09-pipeline-parallelism/"

PANELS = {
    "c09_step": ("c09_step", CODE + "pipeline_stage.py", "run_step",
                 {1: ["arrived = exchange(out, to, source)", "exchange(out, to, None)  # hand",
                      "exchange(None, None, source)"],
                  2: ["x = inputs[i]", "y = targets[i]", "stage.forward("],
                  3: ["stage.backward("],
                  4: ["exchange(out, to, None)  # last"]},
                 "code-wide"),
}

LISTINGS = {
    "c09_split": (CODE + "pipeline_stage.py", "split"),
    "c09_stage": (CODE + "pipeline_stage.py",
                  ("def forward(self, i, came_in", "return None if self.first else came_in.grad")),
    "c09_order": (CODE + "pipeline_schedule.py", "stage_order"),
    "c09_exchange": (CODE + "pipeline_stage.py", "exchange"),
}

OUTPUTS = {
    "c09_timetable": ("a100", CH, "01_timetable"),
    "c09_one_gpu": ("a100", CH, "02_one_gpu"),
    "c09_gradients": ("a100", CH, "03_same_gradients", None,
                      "uv run torchrun --nproc_per_node=4 code/09-pipeline-parallelism/03_same_gradients.py"),
    "c09_beyond": ("a100", CH, "05_beyond_1f1b"),
    "c09_measure": ("a100", CH, "04_measure", None,
                    "uv run torchrun --nproc_per_node=4 code/09-pipeline-parallelism/04_measure.py"),
}


def variables(result) -> dict:
    t = result("a100", CH, "01_timetable")
    one = result("a100", CH, "02_one_gpu")
    g = result("a100", CH, "03_same_gradients")
    m = result("a100", CH, "04_measure")
    G = m["gpus"]
    v: dict = {
        "gpus": G, "blocks": m["blocks"], "layers": m["blocks"] + 2,
        "blocks_per_gpu": m["blocks"] // G,
        "sequences": m["sequences"], "tokens": m["tokens"], "width": f"{m['width']:,}",
        "millions": f"{m['parameters'] / 1e6:.0f}",
        "per_gpu_min": f"{min(m['parameters_per_gpu']) / 1e6:.0f}",
        "per_gpu_max": f"{max(m['parameters_per_gpu']) / 1e6:.0f}",
        "one_forward_ms": f"{one['forward_ms']:.0f}", "one_backward_ms": f"{one['backward_ms']:.0f}",
        "one_step_ms": f"{one['step_ms']:.0f}", "one_m": one["microbatches"],
        "back_over_forward": f"{one['backward_ms'] / one['forward_ms']:.1f}",
        "one_floor_gb": f"{one['floor'] / GB:.2f}", "one_act_gb": f"{one['activations'] / GB:.2f}",
        "boundary_mb": f"{m['boundary_bytes'] / MB:.0f}",
        "handover_ms": f"{m['handover_ms']:.2f}", "handover_messages": m["handover_messages"],
        "floor_gb": f"{m['rows'][0]['floor'][0] / GB:.2f}",
        "floor_share": f"{100 * m['rows'][0]['floor'][0] / one['floor']:.0f}",
        "grad_mb": f"{4 * one['parameters'] / MB:,.0f}",
        "grad_over_message": f"{4 * one['parameters'] / m['boundary_bytes']:.0f}",
        "tt_m": t["microbatches"],
    }
    link = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]  # GB per second
    step_bytes = 2 * NETWORK_M * m["boundary_bytes"]  # everything that crosses one cut in a step
    v["network_m"] = NETWORK_M
    v["network_step_mb"] = f"{step_bytes / MB:.0f}"
    v["network_step_ms"] = f"{2 * NETWORK_M * m['handover_ms']:.0f}"
    v["slow_link_ms"] = f"{1000 * step_bytes / GB / (link / 100):.0f}"  # a link 100 times slower
    beyond = result("a100", CH, "05_beyond_1f1b")
    for row in beyond["interleaved"]:
        v[f"il_m{row['microbatches']}_v{row['chunks']}"] = {
            "idle": f"{100 * row['idle']:.0f}", "messages": row["messages"]}
    for key, row in zip(("whole", "same", "more"), beyond["split"], strict=True):
        v[f"zb_{key}"] = {"ticks": row["ticks"], "idle": f"{100 * row['idle']:.0f}",
                          "held": ", ".join(str(h) for h in row["held"])}
    for name, table in t["tables"].items():
        key = name.replace("-", "_").replace("1f1b", "ofob")
        v[f"tt_{key}_ticks"] = table["ticks"]
        v[f"tt_{key}_idle"] = f"{100 * table['idle']:.0f}"
    # The gradient check: how far the pipeline is from the one-GPU answer, over every schedule.
    checks = [row for rows in g["schedules"].values() for row in rows]
    worst = max(checks, key=lambda r: r["largest_difference"])
    v["grad_m"] = g["microbatches"]
    v["grad_worst"] = f"{worst['largest_difference']:.1e}"
    v["grad_largest"] = f"{max(r['largest_gradient'] for r in checks):.1e}"
    v["grad_tensors"] = sum(r["tensors"] for r in g["schedules"]["1f1b"])
    v["grad_identical"] = sum(r["tensors_identical"] for r in checks)
    v["grad_compared"] = sum(r["tensors"] for r in checks)
    ratio = worst["largest_difference"] / max(r["largest_gradient"] for r in checks)
    twice = max(r["largest_difference"] for r in g["one_gpu_twice"])
    if worst["largest_difference"] == 0:
        v["grad_verdict"] = ("Under every schedule the pipeline's gradients are identical to the "
                             "one-GPU gradients, bit for bit.")
    else:
        v["grad_verdict"] = (
            "The largest difference between a pipeline gradient and the one-GPU gradient, over "
            f"all three schedules, is {worst['largest_difference']:.1e}, about one part in "
            f"{1 / ratio / 1e6:.0f} million of that. A 32-bit number carries about seven significant digits, "
            "so the two computations disagree, where they disagree at all, in the last digit "
            "a gradient can hold.")
    if twice == 0:
        v["grad_yardstick"] = ("The last block of the output is a yardstick: the whole model on one "
                               "GPU, computed twice, agreed with itself exactly in this run.")
    else:
        v["grad_yardstick"] = (
            "The last block of the output shows where even that comes from. It is the whole model "
            "on one GPU, computed twice by the same code on the same data, and it differs from "
            f"itself by up to {twice:.1e}. Some of the routines a GPU uses do not add their "
            "numbers in the same order on every call, and floating-point sums depend slightly "
            "on the order. "
            + ("The pipeline differs from the one-GPU answer by about as much as the one-GPU answer differs from itself."
               if worst["largest_difference"] <= 2 * twice else
               "That rounding, not the pipeline, sets the scale of the differences above."))
    big = next(r for r in m["rows"] if r["schedule"] == "1f1b" and r["microbatches"] == 32)
    v["busy_max"] = f"{max(big['busy_ms']):.0f}"
    v["busy_min"] = f"{min(big['busy_ms']):.0f}"
    v["busy_extra"] = f"{100 * (max(big['busy_ms']) / min(big['busy_ms']) - 1):.0f}"
    v["pace_m32"] = f"{max(big['busy_ms']) * (32 + G - 1) / 32:.0f}"
    for r in m["rows"]:
        key = {"naive": "naive", "fill-drain": "fd", "1f1b": "ofob"}[r["schedule"]]
        v[f"{key}_m{r['microbatches']}"] = {
            "step": f"{r['step_ms']:.0f}", "one": f"{r['one_gpu_ms']:.0f}",
            "speedup": f"{r['speedup']:.2f}", "limit": f"{r['limit']:.2f}",
            "idle": f"{100 * r['idle']:.0f}", "formula": f"{100 * r['idle_formula']:.0f}",
            "act0": f"{r['activations'][0] / GB:.1f}", "act_last": f"{r['activations'][-1] / GB:.1f}",
            "act_max": f"{max(r['activations']) / GB:.1f}",
            "held": ", ".join(str(h) for h in r["held"]),
            "of_limit": f"{100 * r['speedup'] / r['limit']:.0f}",
        }
    return {"c09": v}
