"""Turn the code and the measured results into everything the book includes.

    uv run --no-project --with pygments --with pyyaml python -m bookkit.build

Writes book/_generated/ (figures, panels, listings, page head), book/_variables.yml (every
number the text quotes) and figures/*.svg. Fails if the book refers to code or results that
are missing, so the pages cannot drift away from the scripts.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from pathlib import Path

import yaml

from bookkit import charts, figures, results_root
from bookkit.anim import player
from bookkit.listing import listing, panel, terminal
from bookkit.svg import Fig
from bookkit.theme import page_head

ROOT = Path(__file__).resolve().parent.parent
BOOK, GEN, SVG = ROOT / "book", ROOT / "book" / "_generated", ROOT / "figures"
MACHINES = {"a100": ("nvidia-a100-sxm4-80gb", "A100 server"), "spark": ("nvidia-gb10", "DGX Spark")}
PRIMARY = "a100"  # the machine whose runs the charts show: this book needs several GPUs
GB = 2**30


def result(machine: str, chapter: str, name: str) -> dict:
    path = results_root() / MACHINES[machine][0] / chapter / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"missing result {path}: run `make run` on that machine")
    return json.loads(path.read_text())


def gb(v: float, digits: int = 1) -> str:
    return f"{v / GB:.{digits}f}"


def variables() -> dict:
    v: dict = {}
    for m, (_, pretty) in MACHINES.items():
        inv = result(m, "01-cluster", "01_inventory")
        bw = result(m, "01-cluster", "02_link_bandwidth")
        cr = result(m, "01-cluster", "03_compute_rate")
        act = result(m, "02-memory-wall", "03_activation_growth")
        env = json.loads((results_root() / MACHINES[m][0] / "machine.json").read_text())
        entry = {
            "name": pretty, "gpu": env["gpu"], "gpus": env["gpu_count"],
            "memory_gb": f"{env['memory_gb']:.0f}", "torch": env["torch"].split("+")[0],
            "host_to_gpu": f"{bw['host_to_gpu']:.0f}", "gpu_to_host": f"{bw['gpu_to_host']:.0f}",
            "fp32": f"{cr['fp32_tflops']:.0f}", "bf16": f"{cr['bf16_tflops']:.0f}",
            "bf16_gain": f"{cr['bf16_tflops'] / cr['fp32_tflops']:.0f}",
            "matrix_n": f"{cr['n']:,}", "matrix_ops": f"{2 * cr['n'] ** 3 / 1e12:.1f}",
            "act": {f"t{r['tokens']}": {"fp32": gb(r["fp32"]), "bf16": gb(r["bf16"]),
                                        "diff": f"{(r['bf16'] - r['fp32']) / GB:+.1f}"}
                    for r in act["rows"]},
        }
        first, last = act["rows"][0], act["rows"][-1]
        tokens = last["tokens"] - first["tokens"]
        slope32, slope16 = ((last[k] - first[k]) / tokens for k in ("fp32", "bf16"))
        entry["act"] |= {
            # the 16-bit line: what each extra token costs beside 32-bit, and what is left
            # when the tokens are taken away (the 16-bit copies of the weights)
            "per_token_share": f"{slope16 / slope32 * 100:.0f}",
            "fixed16": gb(first["bf16"] - slope16 * first["tokens"]),
            "shortest": f"{first['tokens']:,}", "longest": f"{last['tokens']:,}",
            "shortest_extra": gb(first["bf16"] - first["fp32"]),
            "longest_saved": gb(last["fp32"] - last["bf16"]),
        }
        if bw["gpu_to_gpu"]:
            pairs = [x for row in bw["matrix"] for x in row if x is not None]
            entry |= {
                "gpu_to_gpu": f"{bw['gpu_to_gpu']:.0f}", "pairs": len(pairs),
                "slowest": f"{min(pairs):.0f}", "fastest": f"{max(pairs):.0f}",
                "link": inv["link_kinds"][0],
                "vs_host": f"{bw['gpu_to_gpu'] / bw['gpu_to_host']:.0f}",
                "ms_per_gb": f"{1000 / bw['gpu_to_gpu']:.1f}",
                "tflop_per_gb": f"{cr['bf16_tflops'] / bw['gpu_to_gpu']:.1f}",
                "raw_gpu_to_gpu": bw["gpu_to_gpu"],
            }
        v[m] = entry
    count = result(PRIMARY, "02-memory-wall", "01_bytes_per_parameter")
    step = result(PRIMARY, "02-memory-wall", "02_measure_step")
    P = count["parameters"]
    cfg = count["config"]
    held = {(r["step"], r["phase"]): r for r in step["rows"]}
    MB = 2**20
    matrices = 3 * cfg["layers"]  # the feed-forward matrices, the only ones not a whole block
    matrix_mb = cfg["width"] * cfg["mlp"] * 4 / MB
    spare_mb = (step["weights"] - P * 4) / MB
    forward_top = held[(step["peak_step"], "forward")]["held"]
    scores = step["batch"] * step["tokens"] * cfg["vocab"] * 4  # the model's output, 32-bit
    v["model"] = {
        "parameters": f"{P:,}", "billions": f"{P / 1e9:.2f}",
        **{k: f"{val:,}" for k, val in count["config"].items()},
        "weights_gb": gb(P * 4), "gradients_gb": gb(P * 4), "optimizer_gb": gb(P * 8),
        "train_gb": gb(P * 16),
        "embedding_m": f"{cfg['vocab'] * cfg['width'] / 1e6:.0f}",
        "layer_m": f"{(4 * cfg['width'] ** 2 + 3 * cfg['width'] * cfg['mlp'] + 2 * cfg['width']) / 1e6:.0f}",
        "ff_share": f"{3 * cfg['width'] * cfg['mlp'] / (4 * cfg['width'] ** 2 + 3 * cfg['width'] * cfg['mlp']) * 100:.0f}",
        "copy16_gb": gb(P * 2),
        "sgd_gb": gb(P * 8), "momentum_gb": gb(P * 12),
    }
    v["step"] = {
        "batch": step["batch"], "tokens": f"{step['tokens']:,}",
        "weights": gb(step["weights"], 2), "gradients": gb(step["gradients"], 2),
        "optimizer": gb(step["optimizer"], 2), "activations": gb(step["activations"]),
        "peak": gb(step["peak"]), "peak_phase": step["peak_phase"],
        "weights_formula": gb(P * 4, 2), "optimizer_formula": gb(P * 8, 2),
        "after_load": gb(held[(0, "loading the weights")]["held"]),
        **{f"s{s}_{p.split()[0]}": gb(held[(s, p)]["held"])
           for s in (1, 2) for p in ("forward", "backward", "optimizer step", "clearing gradients")},
        "times_weights": f"{step['peak'] / step['weights']:.1f}",
        "floor": gb(held[(1, "clearing gradients")]["held"]),
        "floor_times": f"{held[(1, 'clearing gradients')]['held'] / step['weights']:.0f}",
        "weights_spare_mb": f"{spare_mb:.0f}", "ff_matrices": matrices,
        "ff_matrix_mb": f"{matrix_mb:.0f}", "ff_block_mb": f"{matrix_mb + spare_mb / matrices:.0f}",
        "ff_spare_mb": f"{spare_mb / matrices:.0f}",
        "peak_over_forward": gb(step["peak"] - forward_top, 2),
        "scores_gb": gb(scores, 2),
        "peak_over_scores": f"{(step['peak'] - forward_top) / scores:.1f}",
        "per_token_mb": f"{step['activations'] / (step['batch'] * step['tokens']) / MB:.1f}",
        "batch_tokens": f"{step['batch'] * step['tokens']:,}",
        "reserved": gb(step["reserved"]), "end_held": gb(step["rows"][-1]["held"]),
    }
    v["a100"]["grad_send_ms"] = f"{P * 4 / GB / v['a100'].pop('raw_gpu_to_gpu') * 1000:.0f}"
    v["models"] = {f"m{i}": {"name": r["model"], "weights": f"{r['weights_gb']:,.0f}",
                             "train": f"{r['train_gb']:,.0f}", "cards": f"{r['cards']:.1f}"}
                   for i, r in enumerate(count["models"])}
    return v


def build_figures() -> dict[str, Fig]:
    inv = result(PRIMARY, "01-cluster", "01_inventory")
    bw = result(PRIMARY, "01-cluster", "02_link_bandwidth")
    cr = result(PRIMARY, "01-cluster", "03_compute_rate")
    count = result(PRIMARY, "02-memory-wall", "01_bytes_per_parameter")
    step = result(PRIMARY, "02-memory-wall", "02_measure_step")
    act = result(PRIMARY, "02-memory-wall", "03_activation_growth")["rows"]
    short = {"loading the weights": "load", "forward": "fwd", "backward": "bwd",
             "optimizer step": "opt", "clearing gradients": "clear"}
    return {
        "cover": figures.cover(),
        "shape_demo": figures.shape_demo(),
        "cluster_map": figures.cluster_map(inv, bw),
        "bandwidth_matrix": figures.matrix(bw["matrix"], "Copy speed between every pair of GPUs"),
        "links": charts.bar_chart(
            "Copy speed of each kind of link", ["GPU to GPU", "host to GPU", "GPU to host"],
            [bw["gpu_to_gpu"], bw["host_to_gpu"], bw["gpu_to_host"]], "GB per second", "link"),
        "compute": charts.bar_chart(
            "Matrix multiplication speed in two number formats", ["32-bit (fp32)", "16-bit (bf16)"],
            [cr["fp32_tflops"], cr["bf16_tflops"]], "TFLOP per second", "number format"),
        "timed_copy": figures.flow("Timing a copy between two devices", [
            ("Make two buffers", "256 MB at each end of the link"),
            ("Warm up", "a few copies that are not timed"),
            ("Wait, then start the clock", "the GPUs must be idle first"),
            ("Copy ten times", ""),
            ("Wait, then stop the clock", "only finished work counts")]),
        "bytes_per_parameter": figures.bytes_per_parameter(),
        "memory_bar": figures.memory_bar(step),
        "training_step": figures.flow("One training step", [
            ("Forward", "every layer keeps its output"),
            ("Backward", "one gradient per weight"),
            ("Optimizer step", "the weights are updated"),
            ("Clear the gradients", "ready for the next batch")], loop=(1, 4)),
        "step_timeline": charts.line_chart(
            "Memory held after each phase of three training steps",
            [short[r["phase"]] for r in step["rows"]],
            [("held", [r["held"] / GB for r in step["rows"]], "a")],
            "GB held on the GPU", "phase of the step, three steps in a row", unit="GB",
            fmt="{:.1f}", end_labels=False),
        "models": charts.bar_chart(
            "80 GB GPUs needed to hold the training state",
            [r["model"].replace("this chapter's model", "1.2B") for r in count["models"]],
            [r["cards"] for r in count["models"]], "80 GB GPUs", "model size", fmt="{:.1f}"),
        "activations": legend(charts.line_chart(
            "What a forward pass adds, in 32-bit and 16-bit numbers",
            [str(r["tokens"]) for r in act],
            [("32-bit", [r["fp32"] / GB for r in act], "a"),
             ("16-bit", [r["bf16"] / GB for r in act], "b")],
            "GB added by the forward pass", "tokens per sequence", unit="GB", fmt="{:.1f}",
            end_labels=False),
            [(f"32-bit numbers, {act[-1]['fp32'] / GB:.1f} GB at {act[-1]['tokens']:,} tokens", "a"),
             (f"16-bit numbers (mixed precision), {act[-1]['bf16'] / GB:.1f} GB", "b")]),
    }


def legend(fig: Fig, entries: list[tuple[str, str]], x: float = 92, y: float = 66) -> Fig:
    """Name the lines of a chart in its empty top-left corner, between two grid lines."""
    for i, (name, cls) in enumerate(entries):
        yy = y + 20 * i
        fig.o.append(f'<polyline points="{x:g},{yy:g} {x + 26:g},{yy:g}" class="f-series {cls}"/>')
        fig.o.append(f'<circle cx="{x + 13:g}" cy="{yy:g}" r="4" class="f-dot {cls}"/>')
        fig.text(x + 36, yy + 4, name, "f-tick strong")
    return fig


PANELS = {
    "timed_copy": ("timed_copy", "code/01-cluster/02_link_bandwidth.py", "copy_rate",
                   {1: ["buffer(src), buffer(dst)"], 2: ["range(WARMUP)", "not timed"],
                    3: ["start = now()"], 4: ["range(REPEATS)", "b.copy_(a)"],
                    5: ["seconds = now()", "return BUFFER_BYTES"]},
                   "code-wide"),
    "training_step": ("training_step", "code/02-memory-wall/02_measure_step.py",
                      ("# forward: every layer", 'record(step, "clearing gradients")'),
                      {1: ["# forward:", "logits = model(ids)", "loss = F.cross_entropy",
                           'record(step, "forward")'],
                       2: ["# backward:", "loss.backward()", "del logits", 'record(step, "backward")'],
                       3: ["# Adam creates", "optimizer.step()", 'record(step, "optimizer step")'],
                       4: ["# the gradients are dropped", "optimizer.zero_grad",
                           'record(step, "clearing gradients")']},
                      "code-wide"),
}

OUTPUTS = {
    "inventory": (PRIMARY, "01-cluster", "01_inventory"),
    "bandwidth": (PRIMARY, "01-cluster", "02_link_bandwidth"),
    "bandwidth_spark": ("spark", "01-cluster", "02_link_bandwidth"),
    "compute": (PRIMARY, "01-cluster", "03_compute_rate"),
    "bytes": (PRIMARY, "02-memory-wall", "01_bytes_per_parameter"),
    "step": (PRIMARY, "02-memory-wall", "02_measure_step"),
    "activations": (PRIMARY, "02-memory-wall", "03_activation_growth"),
}

LISTINGS = {
    "count_parameters": ("code/02-memory-wall/llama_shape.py", "count_parameters"),
    "record": ("code/02-memory-wall/02_measure_step.py", "record"),
    "timer": ("code/01-cluster/02_link_bandwidth.py", "now"),
}


def output(machine: str, chapter: str, script: str, clip=None, command: str = "") -> str:
    """The saved output of one script on one machine, as a terminal card."""
    path = results_root() / MACHINES[machine][0] / chapter / f"{script}.txt"
    if not path.exists():
        raise SystemExit(f"missing output {path}: run `make run` on that machine")
    command = command or f"uv run python code/{chapter}/{script}.py"
    return terminal(command, path.read_text(), f"on the {MACHINES[machine][1]}", clip)


def chapter_modules() -> list:
    """Each later chapter keeps its figures, panels and numbers in bookkit/chapters/chNN.py."""
    import bookkit.chapters as package
    names = sorted(m.name for m in pkgutil.iter_modules(package.__path__))
    return [importlib.import_module(f"bookkit.chapters.{name}") for name in names]


def raw(html: str) -> str:
    return "```{=html}\n" + html + "\n```\n"


def main() -> None:
    figs = build_figures()
    panels, listings, outputs, numbers = dict(PANELS), dict(LISTINGS), dict(OUTPUTS), variables()
    animations: dict = {}
    for module in chapter_modules():
        for target, extra in ((figs, module.figures(result)), (panels, getattr(module, "PANELS", {})),
                              (listings, getattr(module, "LISTINGS", {})),
                              (outputs, getattr(module, "OUTPUTS", {})),
                              (animations, getattr(module, "animations", lambda r: {})(result)),
                              (numbers, getattr(module, "variables", lambda r: {})(result))):
            clash = set(target) & set(extra)
            if clash:
                raise SystemExit(f"{module.__name__} reuses the names {sorted(clash)}")
            target.update(extra)
    # Everything is made in memory first, so a failure leaves the last good build in place.
    files: dict[Path, str] = {}
    for name, fig in figs.items():
        files[SVG / f"{name}.svg"] = fig.standalone()
        files[GEN / f"fig_{name}.html"] = raw(f'<div class="ias-figure">{fig.inline()}</div>')
    for name, frames in animations.items():
        files[GEN / f"anim_{name}.html"] = raw(player(frames))
    for name, (fig, path, scope, steps, layout) in panels.items():
        files[GEN / f"panel_{name}.html"] = raw(panel(figs[fig].inline(), path, scope, steps, layout))
    for name, spec in outputs.items():
        files[GEN / f"out_{name}.html"] = raw(output(*spec))
    for name, (path, scope) in listings.items():
        files[GEN / f"code_{name}.html"] = raw(listing(path, scope))
    files[GEN / "head.html"] = page_head()
    files[BOOK / "_variables.yml"] = ("# Generated by bookkit.build from results/. Do not edit.\n"
                                      + yaml.safe_dump(numbers, sort_keys=False))
    GEN.mkdir(parents=True, exist_ok=True)
    SVG.mkdir(exist_ok=True)
    for old in list(GEN.glob("*")) + list(SVG.glob("*.svg")):
        if old not in files:
            old.unlink()
    for path, text in files.items():
        path.write_text(text)
    print(f"built {len(figs)} figures, {len(animations)} animations, {len(panels)} code panels, "
          f"{len(listings)} listings, {len(outputs)} outputs")


if __name__ == "__main__":
    main()
