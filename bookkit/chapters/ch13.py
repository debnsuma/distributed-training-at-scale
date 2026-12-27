"""Chapter 13, checkpoints, failures and hangs: figures, animations, code panels and numbers."""

from __future__ import annotations

import math

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "13-checkpoints-and-failures"
DIR = f"code/{CH}"
GB = 2**30
COUNTS = (1, 2, 4, 8)  # the GPU counts of the sharded save


def _outline(f: Fig, x: float, y: float, w: float, h: float) -> None:
    """A black edge round a tinted area, the way the kit's own memory bar draws one."""
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
               'stroke="var(--ink)" stroke-width="1.4"/>')


def _bracket(f: Fig, a: float, b: float, y: float, text: str) -> None:
    f.o.append(f'<path d="M{a + 2:g},{y} V{y - 8} H{b - 2:g} V{y}" class="f-wire"/>')
    f.text((a + b) / 2, y - 16, text, "f-lbl small", "middle")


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


# Pictures


def contents() -> Fig:
    """What a checkpoint holds, beside what training holds: to scale for the large parts."""
    f = Fig(720, 300, "What a checkpoint holds for each parameter and for the run")
    x0, seg, y = 24, 150, 70
    parts = [("the weight", "f-cell"), ("Adam: average", "f-cell mask"),
             ("Adam: avg of squares", "f-cell mask")]
    for i, (name, cls) in enumerate(parts):
        x = x0 + i * seg
        f.rect(x, y, seg, 46, cls)
        _outline(f, x, y, seg, 46)
        f.text(x + seg / 2, y + 20, name, "f-lbl small", "middle")
        f.text(x + seg / 2, y + 38, "4 bytes", "f-tick strong", "middle")
    gx = x0 + 3 * seg + 12
    f.rect(gx, y, seg, 46, "f-chip ghost")
    f.text(gx + seg / 2, y + 20, "its gradient", "f-lbl small mute", "middle")
    f.text(gx + seg / 2, y + 38, "4 bytes", "f-tick", "middle")
    _bracket(f, x0, x0 + 3 * seg, y - 8, "saved for every parameter: 12 bytes *")
    f.text(x0 + 1.5 * seg + 128, y - 24, "P", "f-dim dP", "middle")
    f.text(gx + seg / 2, y - 24, "not saved", "f-lbl small mute", "middle")
    f.text(gx + seg / 2, y + 66, "the next step computes it again", "f-lbl small mute", "middle")

    y2 = 196
    f.tag(x0, y2 - 34, "saved once for the run")
    for i, (name, w) in enumerate((("step", 70), ("data position", 130))):
        x = x0 + (0 if i == 0 else 84)
        f.rect(x, y2, w, 34, "f-chip")
        f.text(x + w / 2, y2 + 22, name, "f-lbl small", "middle")
    rx = 330
    f.tag(rx, y2 - 34, "saved by every rank")
    for g in range(8):
        f.rect(rx + g * 44, y2, 38, 34, "f-chip hot")
        f.text(rx + g * 44 + 19, y2 + 22, g, "f-tick strong", "middle")
    f.text(rx, y2 + 54, "random generators: one state for each of the", "f-lbl small")
    f.text(rx + 292, y2 + 54, "G", "f-dim dG")
    f.text(rx + 308, y2 + 54, "ranks", "f-lbl small")
    f.text(x0, y2 + 54, "a few numbers", "f-lbl small mute")
    f.text(x0, 290, "The top row is to scale. Everything in the bottom row together is a few "
           "kilobytes.", "f-lbl small mute")
    return f


def observed(dead: dict) -> Fig:
    """Each experiment of 06_dead_rank.py as one row: what every rank was doing afterwards."""
    rows, n = dead["rows"], dead["gpus"]
    cw, x0, top, pitch = 62, 24, 48, 100
    f = Fig(720, top + len(rows) * pitch + 4, "What every rank was doing after one was taken out")
    for i, row in enumerate(rows):
        y = top + i * pitch
        f.tag(x0, y - 26, row["name"])
        for cell in row["seen"]:
            x = x0 + cell["rank"] * (cw + 6)
            waiting = cell["doing"].startswith("waiting")
            if cell["condition"] == "dead":
                f.rect(x, y, cw, 36, "f-box dark")
                f.text(x + cw / 2, y + 23, "dead", "f-lbl small inv", "middle")
            elif cell["condition"] == "frozen":
                f.rect(x, y, cw, 36, "f-chip ghost")
                f.text(x + cw / 2, y + 23, "frozen", "f-lbl small", "middle")
            else:
                f.rect(x, y, cw, 36, "f-chip hot" if waiting else "f-chip")
                f.text(x + cw / 2, y + 23, "waits" if waiting else "works", "f-lbl small",
                       "middle")
            f.text(x + cw / 2, y + 52, f"rank {cell['rank']}", "f-tick", "middle")
        x = x0 + n * (cw + 6) + 8
        if row["gave_up"]:
            f.text(x, y + 16, "all gone after", "f-lbl small")
            f.text(x, y + 34, f"{row['ended']:.0f} s", "f-tick strong")
        else:
            f.text(x, y + 16, "still there after", "f-lbl small")
            f.text(x, y + 34, f"{dead['limit']} s", "f-tick strong")
    f.text(x0, f.h - 10, f"The state of each rank {dead['watch']} seconds after the failure. "
           "Marigold: waiting inside the all-reduce.", "f-lbl small mute")
    return f


# The kill and the restart, one frame at a time


def timeline_frame(stage: int, run: dict) -> Fig:
    steps, saved, reached = run["steps"], run["saved"], run["reached"]
    every = run["on_disk"][0]  # the first checkpoint was written after this many steps
    f = Fig(720, 250, "A run that is killed and restarted from its newest checkpoint")
    x0, w, y = 40, 640, 120
    at = lambda s: x0 + w * s / steps  # noqa: E731
    progress = [saved, reached, reached, saved, reached, steps][stage]
    dead = stage == 2
    # the eight ranks
    f.text(x0, 34, "the job", "f-lbl small mute")
    for g in range(run["gpus"]):
        f.rect(x0 + 62 + g * 34, 18, 28, 24, "f-chip ghost" if dead else "f-chip")
        f.text(x0 + 76 + g * 34, 35, g, "f-tick" if dead else "f-tick strong", "middle")
    f.text(x0 + 62 + run["gpus"] * 34 + 10, 35,
           ["first run", "first run", "killed", "second run", "second run", "second run"][stage],
           "f-lbl small")
    # the track of steps
    f.rect(x0, y, w, 30, "f-cell")
    if progress:
        f.rect(x0, y, at(progress) - x0, 30, "f-cell cached")
    if stage in (2, 3):  # the work that no checkpoint holds
        f.rect(at(saved), y, at(reached) - at(saved), 30, "f-cell hot")
        f.text((at(saved) + at(reached)) / 2, y - 10, "lost", "f-lbl small", "middle")
    _outline(f, x0, y, w, 30)
    f.line(at(progress), y - 6, at(progress), y + 36, "f-axis")
    for s in range(0, steps + 1, every):
        f.text(at(s), y + 52, s, "f-tick", "middle")
    f.text(x0 + w / 2, y + 72, "training step", "f-tick", "middle")
    # the checkpoints on disk
    f.text(x0, y - 42, "on disk", "f-lbl small mute")
    last_kept = saved if stage < 5 else steps
    last_kept = max(last_kept, (progress // every) * every) if stage >= 4 else last_kept
    for s in range(every, steps + 1, every):
        if s <= last_kept:
            f.rect(at(s) - 9, y - 34, 18, 18, "f-box dark")
            f.wire([(at(s), y - 16), (at(s), y - 1)], arrow=False)
        else:
            f.rect(at(s) - 9, y - 34, 18, 18, "f-chip ghost")
    f.swatch(x0, 232, "f-cell cached", "steps trained")
    f.swatch(x0 + 150, 232, "f-box dark", "complete checkpoint")
    f.swatch(x0 + 352, 232, "f-cell hot", "work lost by the kill")
    return f


def timeline_frames(run: dict) -> list[tuple[Fig, str]]:
    saved, reached = run["saved"], run["reached"]
    captions = [
        f"The job commits a checkpoint every {run['on_disk'][0]} steps. Step {saved} is safely on disk.",
        f"It trains on to step {reached}. Those steps exist only in GPU memory.",
        f"Every process is killed at once. The {run['lost']} steps since the checkpoint are gone.",
        f"The same command starts again and loads the newest complete checkpoint: step {saved}.",
        f"Steps {saved + 1} to {reached} are computed a second time, with the same losses, bit for bit.",
        f"The run finishes step {run['steps']} with the weights of a run that was never interrupted.",
    ]
    return [(timeline_frame(i, run), text) for i, text in enumerate(captions)]


# A collective that never completes, one frame at a time


def hang_frame(stage: int, n: int, victim: int) -> Fig:
    f = Fig(720, 250, "One rank dies and the others wait for it inside a collective")
    bw, gap, x0, y = 72, 12, 30, 44
    gone = stage >= 3
    in_collective = stage in (1, 4, 5)
    bar_y = 168
    f.rect(x0, bar_y, n * bw + (n - 1) * gap, 30, "f-cell hot" if in_collective else "f-cell mask")
    _outline(f, x0, bar_y, n * bw + (n - 1) * gap, 30)
    f.text(x0 + (n * bw + (n - 1) * gap) / 2, bar_y + 20,
           "all-reduce: needs every rank before it can give anyone an answer", "f-lbl small",
           "middle")
    for g in range(n):
        x = x0 + g * (bw + gap)
        if gone and g == victim:
            f.rect(x, y, bw, 56, "f-box dark")
            f.text(x + bw / 2, y + 24, f"rank {g}", "f-lbl small inv", "middle")
            f.text(x + bw / 2, y + 43, "dead", "f-lbl small inv", "middle")
            continue
        state = ["works", "arrived", "works", "works", "arrived", "waits", "gave up"][stage]
        f.rect(x, y, bw, 56, "f-chip ghost" if stage == 6 else "f-chip hot" if stage == 5
               else "f-chip")
        f.text(x + bw / 2, y + 24, f"rank {g}", "f-lbl small", "middle")
        f.text(x + bw / 2, y + 43, state, "f-tick strong", "middle")
        if in_collective:
            f.wire([(x + bw / 2, y + 56), (x + bw / 2, bar_y - 1)])
    f.text(x0, 228, ["step 1", "step 1", "step 2", "step 2", "step 2", "step 2, seconds later",
                     "step 2, after the timeout"][stage], "f-lbl small mute")
    return f


def hang_frames(dead: dict) -> list[tuple[Fig, str]]:
    n, v = dead["gpus"], dead["victim"]
    captions = [
        "Every rank works alone on its own share of the batch.",
        f"Each rank enters the all-reduce. It completes only when all {n} have arrived.",
        "It completes, every rank has the sum, and the next step begins.",
        f"During that step rank {v} is killed. No message is sent to anyone.",
        f"The other {n - 1} ranks finish their work and enter the all-reduce as usual.",
        f"The contribution of rank {v} never comes. The others cannot tell late from dead, so they wait.",
        "When the timeout of the process group runs out, each survivor gives up with an error.",
    ]
    return [(hang_frame(i, n, v), text) for i, text in enumerate(captions)]


def _hours(h: float) -> str:
    return f"{h:,.0f}" if h >= 100 else f"{h:.1f}"


# What the build collects


def _shards(result) -> dict:
    return {g: result("a100", CH, f"03_one_writer_or_shards_g{g}") for g in COUNTS}


def figures(result) -> dict:
    parts = result("a100", CH, "01_what_to_save")
    save = result("a100", CH, "02_save_time")["rows"]
    shards = _shards(result)
    often = result("a100", CH, "04_how_often")
    dead = result("a100", CH, "06_dead_rank")
    stop, steps = parts["stop"], parts["steps"]
    picked = list(range(stop, steps, 3)) + [steps - 1]  # every third step after the restart
    big = save[-1]
    return {
        "c13_contents": contents(),
        "c13_drift": _with_legend(charts.line_chart(
            "Loss after the restart, with a complete checkpoint and with the step missing",
            [str(s + 1) for s in picked],
            [("never interrupted", [parts["reference"][s] for s in picked], "a"),
             ("restart without the step", [parts["rows"][1]["losses"][s - stop] for s in picked],
              "b")],
            "loss", "training step", end_labels=False),
            [("never interrupted", "a"), ("weights and optimizer restored, step lost", "b")]),
        "c13_gap": charts.bar_chart(
            "Largest difference in loss from the uninterrupted run",
            ["weights", "+ optimizer", "+ step", "+ data", "+ random"],
            [r["gap"] for r in parts["rows"]], "largest gap in loss",
            "what the restarted run restored", fmt="{:.3f}"),
        "c13_atomic": flow("Writing a checkpoint that a crash cannot damage", [
            ("Write beside the old one", "under a temporary name"),
            ("Wait for the disk", "until then it may be only in memory"),
            ("Rename", "one step: old file or new, never half"),
            ("Wait for the folder", "so the rename is on the disk too")]),
        "c13_save_time": _with_legend(charts.line_chart(
            "Time to save and to load a checkpoint as the model grows",
            [f"{r['parameters'] / 1e6:.0f}M" for r in save],
            [("save", [r["save"] for r in save], "a"), ("load", [r["load"] for r in save], "b")],
            "seconds", "parameters in the model", end_labels=False),
            [("save", "a"), ("load", "b")]),
        "c13_save_parts": charts.bar_chart(
            "Where the time of one save and one load goes",
            ["GPU to host", "write", "wait for disk", "read", "host to GPU"],
            [big["to_host"], big["write"], big["disk"], big["read"], big["to_gpu"]],
            "seconds", f"the {big['bytes'] / GB:.1f} GB checkpoint", fmt="{:.2f}"),
        "c13_shards": _with_legend(charts.line_chart(
            "Saving state that is split over the ranks",
            [str(g) for g in COUNTS],
            [("one writer", [shards[g]["one_writer"] for g in COUNTS], "a"),
             ("every rank writes", [shards[g]["shards"] for g in COUNTS], "b")],
            "seconds", f"ranks sharing {shards[8]['bytes'] / GB:.0f} GB of state",
            end_labels=False),
            [("one writer", "a"), ("every rank writes its share", "b")]),
        "c13_interval": charts.line_chart(
            "Time lost against how often the job checkpoints",
            [f"{r['interval'] / 60:.0f}" for r in often["sweep"]],
            [("simulated", [100 * r["simulated"] for r in often["sweep"]], "a")],
            "% of the run lost", f"minutes between checkpoints, {often['gpus']} GPUs",
            end_labels=False),
        "c13_observed": observed(dead),
    }


def animations(result) -> dict:
    return {"c13_timeline": timeline_frames(result("a100", CH, "05_kill_and_resume")),
            "c13_hang": hang_frames(result("a100", CH, "06_dead_rank"))}


PANELS = {
    "c13_save": ("c13_atomic", f"{DIR}/checkpoint.py", "save",
                 {1: ["tmp = path.with_name", "torch.save(state, tmp)"], 2: ["to_disk(tmp)"],
                  3: ["os.replace(tmp, path)"], 4: ["to_disk(path.parent)"]}, "code-wide"),
}

LISTINGS = {
    "c13_snapshot": (f"{DIR}/01_what_to_save.py", "snapshot"),
    "c13_train": (f"{DIR}/01_what_to_save.py", "train"),
    "c13_measure": (f"{DIR}/02_save_time.py", ("state = {", "optimizer.load_state_dict(loaded")),
    "c13_shards": (f"{DIR}/03_one_writer_or_shards.py", ("def one_writer", "waits for the slowest writer")),
    "c13_simulate": (f"{DIR}/04_how_often.py", "simulate"),
    "c13_resume": (f"{DIR}/train.py", ("found = checkpoint.latest()", "checkpoint.set_random_state(")),
    "c13_save_checkpoint": (f"{DIR}/train.py", "save_checkpoint"),
    "c13_worker": (f"{DIR}/worker.py", ("for step in range", "really waits")),
}

_TORCHRUN = "uv run torchrun --nproc_per_node={g} " + f"{DIR}/03_one_writer_or_shards.py"
OUTPUTS = {
    "c13_parts": ("a100", CH, "01_what_to_save"),
    "c13_save": ("a100", CH, "02_save_time"),
    "c13_shards_g8": ("a100", CH, "03_one_writer_or_shards_g8", None, _TORCHRUN.format(g=8)),
    "c13_shards_spark": ("spark", CH, "03_one_writer_or_shards_g2", None, _TORCHRUN.format(g=2)),
    "c13_often": ("a100", CH, "04_how_often"),
    "c13_resume": ("a100", CH, "05_kill_and_resume"),
    "c13_dead": ("a100", CH, "06_dead_rank"),
}


def variables(result) -> dict:
    parts = result("a100", CH, "01_what_to_save")
    save = result("a100", CH, "02_save_time")["rows"]
    spark = result("spark", CH, "02_save_time")["rows"]
    shards = _shards(result)
    often = result("a100", CH, "04_how_often")
    run = result("a100", CH, "05_kill_and_resume")
    dead = result("a100", CH, "06_dead_rank")
    bw = result("a100", "01-cluster", "02_link_bandwidth")
    big, small = save[-1], save[0]
    rows = parts["rows"]
    alone, sup, frozen = dead["rows"]
    waiting = sum(1 for c in alone["seen"] if c["condition"] == "alive"
                  and c["doing"].startswith("waiting"))
    stages = lambda r: max((("the copy to host memory", r["to_host"]), ("the write", r["write"]),  # noqa: E731
                            ("the wait for the disk", r["disk"])), key=lambda t: t[1])
    sb = spark[-1]
    spark_saves = (f"Its {len(sb['saves'])} saves of that checkpoint took "
                   + ", ".join(f"{x:.1f}" for x in sb["saves"][:-1]) + f" and {sb['saves'][-1]:.1f} seconds")
    if sb["saves"][0] == max(sb["saves"]) and sb["saves"][0] > 1.2 * sb["save"]:
        spark_saves += (f", so a script that timed only the first would have reported a save "
                        f"{sb['saves'][0] / sb['save']:.1f} times as slow as the one in the middle.")
    else:
        spark_saves += "."
    v = {
        "steps": parts["steps"], "stop": parts["stop"], "after": parts["steps"] - parts["stop"],
        "by_default": parts["by_default"], "when_asked": parts["when_asked"],
        "gap": {f"p{i + 1}": f"{r['gap']:.3f}" for i, r in enumerate(rows)},
        "equal": {f"p{i + 1}": r["equal"] for i, r in enumerate(rows)},
        "loss_stop": f"{parts['reference'][parts['stop']]:.2f}",
        "loss_end": f"{parts['reference'][-1]:.2f}",
        "loss_end_nostep": f"{rows[1]['losses'][-1]:.2f}",
        "save": {
            "small_m": f"{small['parameters'] / 1e6:.0f}", "big_m": f"{big['parameters'] / 1e6:.0f}",
            "small_gb": f"{small['bytes'] / GB:.2f}", "big_gb": f"{big['bytes'] / GB:.1f}",
            "bytes_per": f"{big['bytes'] / big['parameters']:.1f}",
            "small_s": f"{small['save']:.1f}", "big_s": f"{big['save']:.1f}",
            "big_load_s": f"{big['load']:.1f}",
            "to_host": f"{big['to_host']:.2f}", "write": f"{big['write']:.2f}",
            "disk": f"{big['disk']:.2f}", "read": f"{big['read']:.2f}",
            "to_gpu": f"{big['to_gpu']:.2f}",
            "rate": f"{big['bytes'] / GB / big['save']:.2f}",
            "load_rate": f"{big['bytes'] / GB / big['load']:.2f}",
            "size_ratio": f"{big['bytes'] / small['bytes']:.1f}",
            "time_ratio": f"{big['save'] / small['save']:.1f}",
            "slowest": max((("the copy to host memory", big["to_host"]),
                            ("the write", big["write"]),
                            ("the wait for the disk", big["disk"])), key=lambda t: t[1])[0],
            "link_ratio": f"{bw['gpu_to_gpu'] / (big['bytes'] / GB / big['save']):.0f}",
            "b70_min": f"{70e9 * 12 / GB / (big['bytes'] / GB / big['save']) / 60:.0f}",
            "b70_gb": f"{70e9 * 12 / GB:,.0f}",
            "repeats": result("a100", CH, "02_save_time")["repeats"],
            "spark_big_s": f"{spark[-1]['save']:.1f}",
            "spark_to_host": f"{spark[-1]['to_host']:.1f}",
            "spark_slowest": stages(sb)[0], "spark_slowest_s": f"{stages(sb)[1]:.1f}",
            "spark_saves": spark_saves,
            "spark_rate": f"{spark[-1]['bytes'] / GB / spark[-1]['save']:.2f}",
        },
        "shards": {
            "gb": f"{shards[8]['bytes'] / GB:.0f}", "repeats": shards[8]["repeats"],
            **{f"one_g{g}": f"{shards[g]['one_writer']:.1f}" for g in COUNTS},
            **{f"many_g{g}": f"{shards[g]['shards']:.1f}" for g in COUNTS},
            "gather_g8": f"{shards[8]['gather']:.2f}", "write_g8": f"{shards[8]['write']:.1f}",
            "gain_g8": f"{shards[8]['one_writer'] / shards[8]['shards']:.1f}",
            "gather_pct": f"{100 * shards[8]['gather'] / shards[8]['one_writer']:.0f}",
        },
        "often": {
            "save": f"{often['save']:.0f}", "restart": f"{often['restart'] / 60:.0f}",
            "gpu_hours": f"{often['gpu_hours']:,}",
            "gpu_years": f"{often['gpu_hours'] / 8766:.1f}",
            **{f"g{r['gpus']}": {"between": _hours(r["between_failures"] / 3600),
                                  "interval": f"{r['interval'] / 60:.0f}",
                                  "waste": f"{100 * r['waste']:.2f}"} for r in often["sizes"]},
            "gpus": often["gpus"], "best": f"{often['best'] / 60:.0f}",
            "at_best": f"{100 * often['sweep'][4]['simulated']:.1f}",
            "short": f"{often['sweep'][0]['interval'] / 60:.0f}",
            "at_short": f"{100 * often['sweep'][0]['simulated']:.0f}",
            "long": f"{often['sweep'][-1]['interval'] / 3600:.0f}",
            "at_long": f"{100 * often['sweep'][-1]['simulated']:.0f}",
            "half": f"{100 * often['sweep'][3]['simulated']:.1f}",
            "double": f"{100 * often['sweep'][5]['simulated']:.1f}",
            # the interval for this chapter's own largest checkpoint, by the same formula
            "own": f"{math.sqrt(2 * big['save'] * often['sizes'][0]['between_failures']) / 60:.0f}",
        },
        "run": {
            "gpus": run["gpus"], "steps": run["steps"], "reached": run["reached"],
            "saved": run["saved"], "lost": run["lost"], "first": run["saved"] + 1,
            "every": run["on_disk"][0], "kept": len(run["on_disk"]),
            "before": run["before"], "before_of": run["before_of"],
            "after": run["after"], "after_of": run["after_of"], "left": run["left"],
        },
        "dead": {
            "gpus": dead["gpus"], "victim": dead["victim"], "watch": dead["watch"],
            "limit": dead["limit"], "survivors": dead["gpus"] - 1, "waiting": waiting,
            "alone_first": f"{alone['first']:.0f}", "alone_s": f"{alone['ended']:.0f}",
            "sup_s": f"{sup['ended']:.1f}", "frozen_first": f"{frozen['first']:.0f}",
            "frozen_s": f"{frozen['ended']:.0f}", "line": alone["line"], "left": dead["left"],
            "step": alone["seen"][0]["doing"].split()[-1],
            # "Operation timed out after 15271 ms", as the survivors of the first experiment said it
            "noticed": f"{int(alone['said'].split('after ')[1].split()[0]) / 1000:.0f}",
        },
    }
    return {"c13": v}
