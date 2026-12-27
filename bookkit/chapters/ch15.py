"""Chapter 15, feeding the GPUs: figures, the animation, code panels, outputs and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "15-feeding-the-gpus"
DIR = f"code/{CH}"
COUNTS = (1, 2, 4, 8)
WORKERS = (0, 1, 2, 4, 8, 16)
READY, FILE, UNPINNED = "batch already on the GPU", "token file", "token file, not pinned"


def feeds(result) -> dict:
    return {g: result("a100", CH, f"05_feed_g{g}") for g in COUNTS}


def text_row(run: dict, w: int, size: str = "small") -> dict:
    return run[size]["rows"][f"text, {w} workers"]


def total(row: dict) -> float:
    return row["wait_ms"] + row["compute_ms"] + row["sync_ms"]


def share(row: dict) -> float:
    return row["wait_ms"] / total(row)


def enough(run: dict) -> int:
    """The smallest number of workers that brings the text loader within 5% of the token file."""
    target = 0.95 * run["small"]["rows"][FILE]["tokens_per_s"]
    return next((w for w in WORKERS if text_row(run, w)["tokens_per_s"] >= target), 0)


def best_text(run: dict) -> int:
    return max(WORKERS, key=lambda w: text_row(run, w)["tokens_per_s"])


def million(v: float, digits: int = 1) -> str:
    return f"{v / 1e6:.{digits}f}"


# ---------------------------------------------------------------- figures


def outline(f: Fig, x, y, w, h):
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.4"/>')


def stages() -> Fig:
    """The road a token travels from a file to the model, and what this chapter does at each stop."""
    f = Fig(720, 250, "The path of a batch from a file on disk to the model on the GPU")
    boxes = [("file on disk", "text or tokens"), ("worker processes", "read, tokenise, stack"),
             ("pinned memory", "the batch, ready"), ("GPU", "the model trains")]
    w, gap, x0, y = 150, 30, 15, 70
    for i, (title, sub) in enumerate(boxes):
        x = x0 + i * (w + gap)
        f.box(x, y, w, 64, title, sub, "f-box dark" if i == 3 else "f-box soft" if i == 0 else "f-box")
        if i == 3:
            f.o[-2] = f.o[-2].replace('class="f-lbl"', 'class="f-lbl inv"')
            f.o[-1] = f.o[-1].replace("f-lbl small mute", "f-lbl small inv")
        if i < 3:
            f.wire([(x + w, y + 32), (x + w + gap - 1, y + 32)])
    f.tag(x0, 20, "the host: processor and main memory")
    f.tag(705, 20, "one rank", "end")
    notes = ["which samples? the shard", "how many processes?", "pinned, and not waiting",
             "sets the demand"]
    for i, note in enumerate(notes):
        x = x0 + i * (w + gap)
        f.text(x + w / 2, y + 88, note, "f-lbl small", "middle")
    f.rect(x0 + w + gap, y + 104, 2 * w + gap, 12, "f-cell hot")
    outline(f, x0 + w + gap, y + 104, 2 * w + gap, 12)
    f.text(x0 + 2 * w + 1.5 * gap, y + 136, "supply: tokens per second the host can deliver",
           "f-lbl small", "middle")
    f.rect(x0 + 3 * (w + gap), y + 104, w, 12, "f-box dark")
    f.text(x0 + 3 * (w + gap) + w / 2, y + 136, "demand", "f-lbl small", "middle")
    f.text(x0, 240, "Training runs at the smaller of the two. Every rank has its own copy of "
           "this road.", "f-lbl small mute")
    return f


CAPTIONS = [
    "A dataset of 16 samples, in the order they sit in the file. Four ranks are waiting.",
    "Epoch 0. Every rank shuffles with the same seed, so every rank holds the same order.",
    "Rank 0 takes every fourth sample of that order, starting at position 0.",
    "Ranks 1, 2 and 3 do the same from positions 1, 2 and 3. Every sample is read exactly once.",
    "Epoch 1. The seed is now one higher, so the shared order is a new one.",
    "The same deal gives every rank a different share from last time. Still exactly once.",
    "The mistake: each rank shuffles with its own seed. Some samples are read twice, some never.",
]


def deal_frame(step: int, tiny: dict) -> Fig:
    """Sixteen samples dealt to four ranks. Only what `step` changes moves."""
    f = Fig(720, 380, "Sixteen samples shuffled with a shared seed and dealt to four ranks")
    n, cell, x0 = 16, 36, 130
    epoch = 1 if step in (4, 5) else 0
    wrong = step == 6
    order = [tiny["right"][epoch][p % 4][p // 4] for p in range(n)]  # the shared shuffle
    shares = tiny["own_seed"] if wrong else tiny["right"][epoch]
    dealt = 0 if step in (0, 1, 4) else 1 if step == 2 else 4  # ranks that hold their share
    held = [i for share_ in shares[:dealt] for i in share_]
    count = {i: held.count(i) for i in range(n)}
    # row 1: the dataset in file order, tinted by how often each sample has been read
    f.text(16, 44, "the dataset", "f-lbl small")
    for i in range(n):
        cls = ("f-cell" if dealt < 4 else "f-cell hot" if count[i] > 1
               else "f-cell waste" if count[i] == 0 else "f-cell cached")
        f.rect(x0 + i * cell, 24, cell - 4, 30, cls)
        f.text(x0 + i * cell + (cell - 4) / 2, 44, i, "f-mono", "middle")
    # row 2: the shared order
    f.text(16, 108, "the shuffle" if not wrong else "four shuffles", "f-lbl small")
    f.text(16, 124, "" if step == 0 or wrong else f"seed + {epoch}", "f-lbl small mute")
    for p in range(n):
        x = x0 + p * cell
        if wrong:
            continue
        if step == 0:
            f.rect(x, 90, cell - 4, 30, "f-chip ghost")
            continue
        taken = p % 4 < dealt
        f.rect(x, 90, cell - 4, 30, "f-cell hot" if step == 2 and p % 4 == 0
               else "f-cell cached" if taken else "f-cell")
        f.text(x + (cell - 4) / 2, 110, order[p], "f-mono", "middle")
        f.text(x + (cell - 4) / 2, 136, f"r{p % 4}", "f-tick", "middle")
    if wrong:
        f.text(x0 + n * cell / 2, 110, "no shared order: every rank made its own",
               "f-lbl small mute", "middle")
    # row 3: the four ranks
    bw, gap = 150, 20
    for r in range(4):
        x = 30 + r * (bw + gap)
        f.rect(x, 170, bw, 110, "f-box soft")
        f.text(x + bw / 2, 192, f"rank {r}", "f-lbl", "middle")
        f.text(x + bw / 2, 268, f"seed {r}" if wrong else "", "f-lbl small mute", "middle")
        for k in range(4):
            cx = x + 9 + k * 34
            if r < dealt:
                i = shares[r][k]
                f.rect(cx, 206, 30, 30, "f-cell hot" if (step == 2 or count[i] > 1) else "f-cell cached")
                f.text(cx + 15, 226, i, "f-mono", "middle")
            else:
                f.rect(cx, 206, 30, 30, "f-chip ghost")
    twice = sorted(i for i in range(n) if count[i] > 1)
    never = sorted(i for i in range(n) if count[i] == 0)
    note = ("Nothing has been read yet." if dealt == 0 else
            "Marigold: the samples rank 0 has taken." if dealt == 1 else
            f"Read more than once (marigold): {len(twice)} samples. "
            f"Never read (grey): {len(never)} samples." if wrong else
            "Every sample sits in exactly one rank's share.")
    f.text(16, 312, note, "f-lbl small")
    f.swatch(16, 350, "f-cell cached", "read once")
    f.swatch(130, 350, "f-cell hot", "look here")
    f.swatch(250, 350, "f-cell waste", "never read")
    return f


def lines(label, xlabels, series, refs, ylabel, xlabel, fmt="{:.1f}", notes=()) -> Fig:
    """A line chart with dashed reference levels. series: (name, values, 'a' or 'b');
    refs: (name, value); notes: lines of legend with no mark of their own. The legend is
    drawn under the chart, where no line can reach."""
    f = Fig(600, 360 + 0 * len(refs), label)
    top = charts.nice_max(max([max(v) for _, v, _ in series] + [v for _, v in refs]))
    x0, x1, y0, y1 = 66, 576, 250, 34
    py = lambda v: y0 - (y0 - y1) * v / top  # noqa: E731
    for i in range(5):
        v = top * i / 4
        f.line(x0, py(v), x1, py(v), "f-rule")
        f.text(x0 - 8, py(v) + 4, f"{v:g}", "f-tick", "end")
    f.line(x0, y0, x1, y0, "f-axis")
    f.text(x0 - 46, 16, ylabel, "f-tick")
    f.text((x0 + x1) / 2, y0 + 38, xlabel, "f-tick", "middle")
    xs = [x0 + 30 + i * (x1 - x0 - 60) / (len(xlabels) - 1) for i in range(len(xlabels))]
    for x, lab in zip(xs, xlabels, strict=True):
        f.text(x, y0 + 18, lab, "f-tick", "middle")
    for _, value in refs:
        f.o.append(f'<line x1="{x0}" y1="{py(value):.1f}" x2="{x1}" y2="{py(value):.1f}" '
                   'class="f-chip ghost"/>')
    for _, values, cls in series:
        pts = [(x, py(v)) for x, v in zip(xs, values, strict=True)]
        f.o.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                   + f'" class="f-series {cls}"/>')
        for x, y in pts:
            f.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="f-dot {cls}"/>')
    y = y0 + 62
    for name, value in refs:
        f.o.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + 28}" y2="{y}" class="f-chip ghost"/>')
        f.text(x0 + 36, y + 4, f"{name}: {fmt.format(value)}", "f-tick strong")
        y += 18
    for name, values, cls in series:
        f.o.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + 28}" y2="{y}" class="f-series {cls}"/>')
        f.text(x0 + 36, y + 4, f"{name}: up to {fmt.format(max(values))}", "f-tick strong")
        y += 18
    for note in notes:
        f.text(x0 + 36, y + 4, note, "f-tick strong")
        y += 18
    f.h = y + 2
    return f


def wait_bars(run: dict) -> Fig:
    """One bar for each way of feeding the small model: time waiting for data, time computing."""
    rows = [("batch already on the GPU", run["small"]["rows"][READY]),
            ("token file", run["small"]["rows"][FILE])]
    rows += [(f"text, {w} workers", text_row(run, w)) for w in WORKERS]
    longest = max(total(r) for _, r in rows)
    f = Fig(720, 44 + len(rows) * 30 + 40, "Where the time of one step goes for each way of feeding the model")
    x0, w = 190, 300
    f.text(x0, 18, f"one step on {run['gpus']} GPUs, to scale", "f-lbl small mute")
    y = 30
    for name, r in rows:
        f.text(16, y + 15, name, "f-lbl small")
        held = min(r.get("stalled_ms", 0.0), r["sync_ms"])  # standing in the all-reduce
        parts = (r["wait_ms"], held, r["sync_ms"] - held, r["compute_ms"])
        x = x0
        for ms, cls in zip(parts, ("f-cell hot", "f-cell cached", "f-cell waste", "f-cell"), strict=True):
            f.rect(x, y, w * ms / longest, 20, cls)
            x += w * ms / longest
        outline(f, x0, y, x - x0, 20)
        f.text(x0 + w + 12, y + 15, f"{total(r):.1f} ms: " + " + ".join(f"{ms:.1f}" for ms in parts),
               "f-tick strong")
        y += 30
    f.swatch(16, y + 18, "f-cell hot", "waiting for its own batch")
    f.swatch(206, y + 18, "f-cell cached", "waiting for another rank's")
    f.swatch(400, y + 18, "f-cell waste", "the all-reduce itself")
    f.swatch(560, y + 18, "f-cell", "computing")
    return f


def figures(result) -> dict:
    supply = result("a100", CH, "03_supply")
    copy = result("a100", CH, "04_copy")
    link = result("a100", "01-cluster", "02_link_bandwidth")["host_to_gpu"]
    fs = feeds(result)
    top = fs[COUNTS[-1]]
    big = copy["payloads"]["batch of images"]["ways"]
    small_rows, large_rows = top["small"]["rows"], top["large"]["rows"]
    return {
        "c15_stages": stages(),
        "c15_loop": flow("One training step, seen from the data side", [
            ("Wait for the next batch", "the loader hands it over"),
            ("Start the copy to the GPU", "and do not wait for it"),
            ("Forward and backward", "on this rank's batch"),
            ("All-reduce the gradients", "the same on every rank"),
            ("Optimizer step", "")], loop=(1, 5)),
        "c15_supply": lines(
            "Tokens per second one loader delivers, against its worker processes",
            [str(w) for w in WORKERS],
            [("tokenising text", [supply["text"][str(w)] / 1e6 for w in WORKERS], "a")],
            [], "million tokens per second", "worker processes"),
        "c15_copy": charts.bar_chart(
            "Speed of a 256 MB copy from host memory to the GPU",
            ["ordinary memory", "pinned memory", "pinned, chapter 1"],
            [big["ordinary memory"]["gb_per_s"], big["pinned memory"]["gb_per_s"], link],
            "GB per second", "where the batch sits in host memory", fmt="{:.1f}"),
        "c15_feed": lines(
            f"Tokens per second on {top['gpus']} GPUs against the workers of each rank",
            [str(w) for w in WORKERS],
            [("tokenising text", [text_row(top, w)["tokens_per_s"] / 1e6 for w in WORKERS], "b")],
            [("the demand, batch already on the GPU", small_rows[READY]["tokens_per_s"] / 1e6)],
            "million tokens per second", "worker processes for each rank",
            notes=[f"token file, no workers: {small_rows[FILE]['tokens_per_s'] / 1e6:.1f}, "
                   "too close to the dashed line to draw apart"]),
        "c15_wait": wait_bars(top),
        "c15_scaling": lines(
            "Tokens per second against the number of GPUs, for two ways of feeding them",
            [str(g) for g in COUNTS],
            [("token file, no workers", [fs[g]["small"]["rows"][FILE]["tokens_per_s"] / 1e6
                                         for g in COUNTS], "a"),
             ("text, no workers", [text_row(fs[g], 0)["tokens_per_s"] / 1e6 for g in COUNTS], "b")],
            [], "million tokens per second", "GPUs"),
        "c15_large": charts.bar_chart(
            f"The large model on {top['gpus']} GPUs, fed three ways",
            ["already on the GPU", "token file", "text, no workers"],
            [large_rows[READY]["tokens_per_s"] / 1e6, large_rows[FILE]["tokens_per_s"] / 1e6,
             text_row(top, 0, "large")["tokens_per_s"] / 1e6],
            "million tokens per second", "how the batch is produced", fmt="{:.2f}"),
    }


def animations(result) -> dict:
    tiny = result("a100", CH, "02_shards")["tiny"]
    return {"c15_deal": [(deal_frame(i, tiny), caption) for i, caption in enumerate(CAPTIONS)]}


PANELS = {
    "c15_loop": ("c15_loop", f"{DIR}/05_feed.py", ("for step in range(WARMUP + steps)", "t4 = now()"),
                 {1: ["batch = next(batches)"], 2: ["non_blocking=True"],
                  3: ["loss_of(model, batch).backward()"],
                  4: ["dist.all_reduce", "for p in model.parameters()"],
                  5: ["optimizer.step()", "optimizer.zero_grad()"]},
                 "code-wide"),
}

LISTINGS = {
    "c15_shard": (f"{DIR}/input_pipeline.py", "shard"),
    "c15_endless": (f"{DIR}/input_pipeline.py", "endless"),
    "c15_text": (f"{DIR}/input_pipeline.py", "TextData.__getitem__"),
    "c15_tokens": (f"{DIR}/input_pipeline.py", "TokenData.__getitem__"),
    "c15_tokenise": (f"{DIR}/corpus.py", "tokenise"),
    "c15_recipes": (f"{DIR}/02_shards.py", ("recipes = {", '"epoch never passed on"')),
    "c15_rate": (f"{DIR}/03_supply.py", "tokens_per_second"),
    "c15_timed": (f"{DIR}/04_copy.py", "timed"),
    "c15_loader": (f"{DIR}/05_feed.py", "loader"),
}


def _torchrun(n: int, script: str) -> str:
    return f"uv run torchrun --nproc_per_node={n} {DIR}/{script}.py"


OUTPUTS = {
    "c15_make": ("a100", CH, "01_make_data"),
    "c15_shards": ("a100", CH, "02_shards", None, _torchrun(8, "02_shards")),
    "c15_supply": ("a100", CH, "03_supply"),
    "c15_copy": ("a100", CH, "04_copy"),
    "c15_copy_spark": ("spark", CH, "04_copy"),
    "c15_feed_g1": ("a100", CH, "05_feed_g1", None, _torchrun(1, "05_feed")),
    "c15_feed_g8": ("a100", CH, "05_feed_g8", None, _torchrun(8, "05_feed")),
}


def variables(result) -> dict:
    made = result("a100", CH, "01_make_data")
    shards = result("a100", CH, "02_shards")
    supply = result("a100", CH, "03_supply")
    copy = result("a100", CH, "04_copy")
    link = result("a100", "01-cluster", "02_link_bandwidth")["host_to_gpu"]
    fs = feeds(result)
    one, top = fs[1], fs[COUNTS[-1]]
    G = top["gpus"]
    v: dict = {
        "gpus": G, "batch": top["batch"], "tokens": top["tokens"], "cores": top["cores"],
        "cores_per_gpu": top["cores"] // G, "spark_cores": result("spark", CH, "03_supply")["cores"],
        "step_tokens": f"{G * top['batch'] * top['tokens']:,}",
        "rank_tokens": f"{top['batch'] * top['tokens']:,}",
    }
    v["data"] = {
        "sequences": f"{made['sequences']:,}", "chars": f"{made['chars']:,}",
        "all_tokens": million(made["sequences"] * made["tokens"]),
        "vocab": f"{made['vocab']:,}", "text_mb": f"{made['text_mb']:.0f}",
        "tokens_mb": f"{made['tokens_mb']:.0f}",
        "tokenise": million(made["tokenise_per_s"]), "read": f"{made['read_per_s'] / 1e6:.0f}",
        "read_gain": f"{made['read_per_s'] / made['tokenise_per_s']:.0f}",
        "open_ms": f"{made['open_ms']:.1f}",
    }
    names = {"right": "shared seed, epoch passed on", "own": "every rank its own seed",
             "stuck": "epoch never passed on"}
    N = shards["samples"]
    v["shard"] = {"samples": f"{N:,}", "per_rank": f"{N // shards['gpus']:,}",
                  "epochs": shards["epochs"]}
    for key, name in names.items():
        r = shards["recipes"][name]
        v["shard"][key] = {
            "once": f"{r['read_once']:,}", "more": f"{r['read_more']:,}",
            "never": f"{r['never_read']:,}", "never_pct": f"{100 * r['never_read'] / N:.0f}",
            "more_pct": f"{100 * r['read_more'] / N:.0f}",
            "repeats_pct": f"{100 * r['rank0_repeats']:.0f}", "total": f"{r['rank0_total']:,}",
            "total_pct": f"{100 * r['rank0_total'] / N:.0f}",
        }
    u = shards["uneven"]
    v["shard"]["uneven"] = {"samples": f"{u['samples']:,}", "per_rank": f"{u['per_rank']:,}",
                            "twice": u["read_twice"]}
    tiny = shards["tiny"]
    held = [i for s in tiny["own_seed"] for i in s]
    v["shard"]["tiny_twice"] = sum(1 for i in range(16) if held.count(i) > 1)
    v["shard"]["tiny_never"] = sum(1 for i in range(16) if held.count(i) == 0)
    v["shard"]["tiny_r0_e0"] = ", ".join(map(str, tiny["right"][0][0]))
    v["shard"]["tiny_r0_e1"] = ", ".join(map(str, tiny["right"][1][0]))
    text = {int(k): val for k, val in supply["text"].items()}
    best = max(text, key=text.get)
    v["supply"] = {
        **{f"w{w}": million(text[w]) for w in WORKERS},
        "file": f"{supply['mapped']['0'] / 1e6:.0f}", "file_w4": f"{supply['mapped']['4'] / 1e6:.0f}",
        "file_gain": f"{supply['mapped']['0'] / text[0]:.0f}",
        "one_worker_pct": f"{100 * text[1] / text[0]:.0f}",
        "best": best, "best_rate": million(text[best]),
        "best_gain": f"{text[best] / text[0]:.1f}",
        "w16_gain": f"{text[16] / text[0]:.1f}",
        "file_w4_pct": f"{100 * supply['mapped']['4'] / supply['mapped']['0']:.0f}",
    }
    tok, big = copy["payloads"]["batch of tokens"], copy["payloads"]["batch of images"]
    v["copy"] = {
        "tok_kb": f"{tok['bytes'] / 1024:.0f}",
        "tok_ordinary_us": f"{1000 * tok['ways']['ordinary memory']['arrived_ms']:.0f}",
        "tok_pinned_us": f"{1000 * tok['ways']['pinned memory']['arrived_ms']:.0f}",
        "tok_return_us": f"{1000 * tok['ways']['pinned, not waiting']['returned_ms']:.0f}",
        "tok_pin_us": f"{1000 * tok['pin_ms']:.0f}",
        "big_ordinary": f"{big['ways']['ordinary memory']['gb_per_s']:.1f}",
        "big_pinned": f"{big['ways']['pinned memory']['gb_per_s']:.1f}",
        "big_gain": f"{big['ways']['pinned memory']['gb_per_s'] / big['ways']['ordinary memory']['gb_per_s']:.1f}",
        "big_ordinary_ms": f"{big['ways']['ordinary memory']['arrived_ms']:.0f}",
        "big_pinned_ms": f"{big['ways']['pinned memory']['arrived_ms']:.0f}",
        "big_return_ms": f"{big['ways']['pinned, not waiting']['returned_ms']:.2f}",
        "big_pin_ms": f"{big['pin_ms']:.0f}",
        "chapter1": f"{link:.0f}",
        "tok_share_pct": f"{100 * tok['ways']['ordinary memory']['arrived_ms'] / total(one['small']['rows'][READY]):.1f}",
    }
    spark_big = result("spark", CH, "04_copy")["payloads"]["batch of images"]["ways"]
    v["copy"]["spark_ordinary"] = f"{spark_big['ordinary memory']['gb_per_s']:.0f}"
    v["copy"]["spark_pinned"] = f"{spark_big['pinned memory']['gb_per_s']:.0f}"
    rates = [val for row in copy["sockets"] for k, val in row.items() if k.startswith("gpu")]
    v["copy"]["numa_spread"] = f"{100 * (max(rates) - min(rates)) / max(rates):.0f}" if rates else "0"
    for row in copy["sockets"]:
        keys = sorted(k for k in row if k.startswith("gpu"))
        v["copy"][row["socket"]] = {"near": f"{row[keys[0]]:.1f}", "far": f"{row[keys[-1]]:.1f}"}
    for g in COUNTS:
        run = fs[g]
        rows = run["small"]["rows"]
        entry = {
            "ready": million(rows[READY]["tokens_per_s"]), "file": million(rows[FILE]["tokens_per_s"]),
            "unpinned": million(rows[UNPINNED]["tokens_per_s"]),
            "file_pct": f"{100 * rows[FILE]['tokens_per_s'] / rows[READY]['tokens_per_s']:.0f}",
            "file_wait": f"{100 * share(rows[FILE]):.0f}",
            "file_gap": f"{100 * abs(rows[FILE]['tokens_per_s'] / rows[READY]['tokens_per_s'] - 1):.0f}",
            "pin_gap": f"{100 * abs(rows[UNPINNED]['tokens_per_s'] / rows[FILE]['tokens_per_s'] - 1):.0f}",
            "file_wait_ms": f"{rows[FILE]['wait_ms']:.1f}",
            "ready_step": f"{total(rows[READY]):.1f}",
            "ready_sync": f"{rows[READY]['sync_ms']:.1f}",
            "ready_held": f"{rows[READY].get('stalled_ms', 0.0):.1f}",
            "ready_compute": f"{rows[READY]['compute_ms']:.1f}",
            "enough": enough(run), "best": best_text(run),
            "best_rate": million(text_row(run, best_text(run))["tokens_per_s"]),
            "best_pct": f"{100 * text_row(run, best_text(run))['tokens_per_s'] / rows[FILE]['tokens_per_s']:.0f}",
            "processes": g * (1 + best_text(run)),
        }
        for w in WORKERS:
            r = text_row(run, w)
            entry[f"w{w}"] = {"rate": million(r["tokens_per_s"]), "wait": f"{100 * share(r):.0f}",
                              "wait_ms": f"{r['wait_ms']:.1f}", "sync_ms": f"{r['sync_ms']:.1f}",
                              "compute_ms": f"{r['compute_ms']:.1f}", "total_ms": f"{total(r):.1f}",
                              "held_ms": f"{r.get('stalled_ms', 0.0):.1f}",
                              "reduce_ms": f"{r['sync_ms'] - r.get('stalled_ms', 0.0):.1f}",
                              "stalled": f"{100 * (r['wait_ms'] + r.get('stalled_ms', 0.0)) / total(r):.0f}",
                              "pct": f"{100 * r['tokens_per_s'] / rows[READY]['tokens_per_s']:.0f}",
                              "file_pct": f"{100 * r['tokens_per_s'] / rows[FILE]['tokens_per_s']:.0f}"}
        v[f"g{g}"] = entry
    v["pin_gap_max"] = max(int(v[f"g{g}"]["pin_gap"]) for g in COUNTS)
    v["file_gap_max"] = max(int(v[f"g{g}"]["file_gap"]) for g in COUNTS)
    v["scale"] = {
        "file": f"{top['small']['rows'][FILE]['tokens_per_s'] / one['small']['rows'][FILE]['tokens_per_s']:.1f}",
        "ready": f"{top['small']['rows'][READY]['tokens_per_s'] / one['small']['rows'][READY]['tokens_per_s']:.1f}",
        "text0": f"{text_row(top, 0)['tokens_per_s'] / text_row(one, 0)['tokens_per_s']:.1f}",
        "w16_processes": G * 17,
    }
    large = top["large"]["rows"]
    v["large"] = {
        "millions": f"{top['large']['parameters'] / 1e6:.0f}",
        "small_millions": f"{top['small']['parameters'] / 1e6:.1f}",
        "ready": million(large[READY]["tokens_per_s"], 2), "file": million(large[FILE]["tokens_per_s"], 2),
        "text0": million(text_row(top, 0, "large")["tokens_per_s"], 2),
        "text0_wait": f"{100 * share(text_row(top, 0, 'large')):.0f}",
        "text0_pct": f"{100 * text_row(top, 0, 'large')['tokens_per_s'] / large[READY]['tokens_per_s']:.0f}",
        "step_ms": f"{total(large[READY]):.0f}",
        "wait_ms": f"{text_row(top, 0, 'large')['wait_ms']:.0f}",
        "small_wait": f"{100 * share(text_row(top, 0)):.0f}",
    }
    return {"c15": v}
