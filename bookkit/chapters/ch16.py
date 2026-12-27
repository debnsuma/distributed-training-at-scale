"""Chapter 16, from one machine to many: figures, the animation, panels, outputs and numbers."""

from __future__ import annotations

from bookkit.figures import flow
from bookkit.svg import Fig

CH = "16-many-machines"
DIR = "code/16-many-machines"
GB = 2**30
SHOWN_NETWORK = "100 Gb/s"  # the network the drawings use for their computed figures
OUTLINE = 'fill="none" stroke="var(--ink)" stroke-width="1.4"'


def outline(f: Fig, x, y, w, h):
    f.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" {OUTLINE}/>')


def hot_line(f: Fig, pts, width=3.0):
    d = " ".join(f"{x:g},{y:g}" for x, y in pts)
    f.o.append(f'<polyline points="{d}" fill="none" stroke="var(--accent)" stroke-width="{width:g}"/>')


# ---------------------------------------------------------------- figures

def two_servers(cost: dict) -> Fig:
    """Two servers of four GPUs. The thickness of each link is drawn to scale."""
    f = Fig(720, 300, "Two servers: fast links inside each, a much thinner network between them")
    inside, net = cost["inside"], cost["rates"][SHOWN_NETWORK]
    thick = 26
    thin = max(thick * net / inside, 1.2)
    for s, x0 in enumerate((16, 424)):  # two frames of 280, with room between for the label
        f.rect(x0, 34, 280, 236, "f-panel")
        f.tag(x0 + 10, 24, f"server {s}")
        f.rect(x0 + 14, 62, 252, thick, "f-cell hot")
        outline(f, x0 + 14, 62, 252, thick)
        for i in range(4):
            x = x0 + 14 + i * 65.3
            f.wire([(x + 28, 62 + thick), (x + 28, 116)], arrow=False)
            f.rect(x, 116, 56, 44, "f-box dark")
            f.text(x + 28, 143, f"GPU {i}", "f-lbl small inv", "middle")
            f.wire([(x + 28, 160), (x + 28, 190)], arrow=False)
        f.rect(x0 + 14, 190, 252, 60, "f-box soft")
        f.text(x0 + 140, 214, "host: processor, memory", "f-lbl small", "middle")
        f.text(x0 + 140, 234, "and the network card", "f-lbl small", "middle")
    hot_line(f, [(282, 220), (438, 220)], thin)
    f.text(360, 206, "the network", "f-lbl small", "middle")
    f.text(16, 290, f"Thickness to scale: {inside:.0f} GB/s measured inside a server, "
           f"{net:.1f} GB/s computed for a {SHOWN_NETWORK} network.", "f-lbl small mute")
    return f


def rank_cards(two: dict) -> Fig:
    """Every process of the two-node run: its rank, its node, its local rank and its GPU."""
    per_node, rows = two["per_node"], two["rows"]
    f = Fig(720, 214, "The rank, node, local rank and GPU of every process in the two-node run")
    cw = 76
    for n in range(two["nodes"]):
        x0 = 16 + n * 356
        f.rect(x0, 30, 332, 150, "f-panel")
        f.tag(x0 + 10, 20, f"node {n}")
        for r, node, lr, gpu, _pid in rows:
            if node != n:
                continue
            x = x0 + 12 + lr * (cw + 2)
            f.rect(x, 52, cw, 112, "f-box")
            f.text(x + cw / 2, 72, "rank", "f-lbl small mute", "middle")
            f.text(x + cw / 2, 100, r, "f-lbl big", "middle")
            f.text(x + cw / 2, 124, f"cuda:{lr}", "f-mono", "middle")
            f.text(x + cw / 2, 148, f"GPU {gpu}", "f-lbl small", "middle")
    f.text(16, 202, f"rank = node * {per_node} + local rank. A process asks for cuda:local rank; "
           "the bottom line is the GPU it really got.", "f-lbl small mute")
    return f


def link_speeds(cost: dict) -> Fig:
    """Bandwidth inside the server (measured) against advertised network speeds (computed)."""
    rows = [("inside this server", cost["inside"], True)]
    rows += [(f"{name} network", rate, False) for name, rate in reversed(cost["rates"].items())]
    f = Fig(720, 44 + len(rows) * 34, "Bandwidth inside a server against common networks")
    x0, w, top = 170, 400, max(v for _, v, _ in rows)
    for i, (name, value, measured) in enumerate(rows):
        y = 12 + i * 34
        f.text(x0 - 10, y + 16, name, "f-lbl small", "end")
        f.rect(x0, y, w * value / top, 22, "f-bar" if measured else "f-box soft")
        f.text(x0 + w * value / top + 8, y + 16,
               f"{value:.0f} GB/s, measured" if measured else f"{value:.1f} GB/s, computed",
               "f-tick strong")
    f.text(16, 30 + len(rows) * 34, "Bars to scale. A network's figure is its advertised speed "
           "divided by 8: the most it could ever carry.", "f-lbl small mute")
    return f


def two_paths(inside: dict, network: dict) -> Fig:
    """One all-reduce over the server's links and over sockets. Both bars are measured."""
    rows = [("the server's own links", inside["seconds"] * 1000),
            ("sockets, as between servers", network["seconds"] * 1000)]
    f = Fig(720, 44 + len(rows) * 34, "One all-reduce of 1 GB across two halves of one server, over two paths")
    x0, w, top = 200, 380, max(v for _, v in rows)
    for i, (name, value) in enumerate(rows):
        y = 12 + i * 34
        f.text(x0 - 10, y + 16, name, "f-lbl small", "end")
        f.rect(x0, y, max(w * value / top, 1.5), 22, "f-bar")
        f.text(x0 + w * value / top + 8, y + 16, f"{ms(value)} ms, measured", "f-tick strong")
    f.text(16, 30 + len(rows) * 34, "Bars to scale. The same eight GPUs and the same tensor: only "
           "the path between the two halves differs.", "f-lbl small mute")
    return f


def ring_crossing(cost: dict) -> Fig:
    """A ring of eight GPUs over two servers: two of its eight hops cross the network."""
    f = Fig(720, 236, "A ring of eight GPUs across two servers crosses the network twice")
    cw, y = 62, 84
    xs = [34 + i * 78 for i in range(4)] + [398 + i * 78 for i in range(4)]
    for s, x0 in enumerate((16, 380)):
        f.rect(x0, 44, 324, 110, "f-panel")
        f.tag(x0 + 10, 34, f"server {s}")
    for i, x in enumerate(xs):
        f.rect(x, y, cw, 40, "f-box dark")
        f.text(x + cw / 2, y + 25, f"rank {i}", "f-lbl small inv", "middle")
    for i in range(7):
        a, b = xs[i] + cw, xs[i + 1]
        if i == 3:
            hot_line(f, [(a, y + 20), (b, y + 20)])
            f.wire([(b - 12, y + 20), (b, y + 20)])
        else:
            f.wire([(a, y + 20), (b, y + 20)])
    back = [(xs[7] + cw / 2, y + 40), (xs[7] + cw / 2, 184), (xs[0] + cw / 2, 184)]
    hot_line(f, back)
    f.wire([(xs[0] + cw / 2, 184), (xs[0] + cw / 2, y + 41)])
    f.text(360, 204, "the way back also crosses the network", "f-lbl small", "middle")
    f.text(16, 226, "Every hop of a ring carries the same number of bytes, so the two marigold "
           "hops set the pace for all eight GPUs.", "f-lbl small mute")
    return f


def method_cost(cost: dict) -> Fig:
    """Computed time for one step's traffic: inside the server against a network."""
    methods = cost["methods"]
    f = Fig(720, 62 + len(methods) * 58, "Computed time to move one step's traffic for each method")
    x0, w = 176, 300
    top = max(m["network_ms"][SHOWN_NETWORK] for m in methods.values())
    for i, (name, m) in enumerate(methods.items()):
        y = 12 + i * 58
        net, inside = m["network_ms"][SHOWN_NETWORK], m["inside_ms"]
        f.text(x0 - 10, y + 16, name, "f-lbl small", "end")
        f.text(x0 - 10, y + 36, f"{m['bytes'] / GB:.2f} GB in {m['messages']}", "f-tick", "end")
        f.rect(x0, y, max(w * inside / top, 1.5), 18, "f-bar ink")
        f.text(x0 + w * inside / top + 8, y + 14, f"{ms(inside)} ms inside the server",
               "f-tick strong")
        f.rect(x0, y + 22, max(w * net / top, 1.5), 18, "f-bar")
        f.text(x0 + w * net / top + 8, y + 36, f"{ms(net)} ms over the network", "f-tick strong")
    y = 26 + len(methods) * 58
    f.text(16, y, f"All computed: bytes one GPU sends in a step, divided by {cost['inside']:.0f} GB/s "
           f"(measured) and by a {SHOWN_NETWORK} network.", "f-lbl small mute")
    f.text(16, y + 20, "Under each name: the traffic and the number of messages it comes in.",
           "f-lbl small mute")
    return f


def figures(result) -> dict:
    cost = result("a100", CH, "04_cost_between_servers")
    two = result("a100", CH, "01_two_nodes")
    paths = [result("a100", CH, "03_inside_the_server"), result("a100", CH, "03_over_the_network")]
    return {
        "c16_two_servers": two_servers(cost),
        "c16_ranks": rank_cards(two),
        "c16_link_speeds": link_speeds(cost),
        "c16_ring_crossing": ring_crossing(cost),
        "c16_method_cost": method_cost(cost),
        "c16_paths": two_paths(*paths),
        "c16_launch_flow": flow("What every process does when it starts", [
            ("Read the environment", "the launcher wrote it"),
            ("Pick a GPU", "by local rank, not by rank"),
            ("Rendezvous", "meet at the master address"),
            ("Use the group", "any collective now works")]),
    }


# ---------------------------------------------------------------- the animation

CAPTIONS = [
    "The scheduler has granted two servers. Nothing of the job runs on them yet.",
    "One launcher starts on each server. Each is told: two nodes, which one it is, and the master address.",
    "Each launcher starts four processes and writes a rank into the environment of every one.",
    "The launcher of node 0 opens a small store at the master address. It is the meeting point.",
    "Every process connects to the store and reports in.",
    "All eight have checked in, and through the store they learn how to reach one another. One missing process stalls this step.",
    "The processes connect to each other directly: links inside a server, the network between servers.",
    "The first collective crosses all of it. The store carries none of the training data.",
]


def rendezvous_frame(step: int) -> Fig:
    f = Fig(720, 300, "Rendezvous: how the processes of a job on two servers find each other")
    cw = 62
    frames = (16, 404)
    xs = [[x0 + 16 + i * 69 for i in range(4)] for x0 in frames]
    for n, x0 in enumerate(frames):
        f.rect(x0, 30, 300, 250, "f-panel")
        f.tag(x0 + 10, 20, f"node {n}")
        if step >= 1:
            f.rect(x0 + 16, 46, 268, 30, "f-box soft")
            f.text(x0 + 150, 66, f"launcher: node {n} of 2, 4 processes", "f-lbl small", "middle")
        if step >= 6:  # the links inside a server
            f.rect(x0 + 16, 92, 268, 10, "f-cell hot")
        for i, x in enumerate(xs[n]):
            if step >= 2:
                if step >= 6:
                    f.wire([(x + cw / 2, 102), (x + cw / 2, 118)], arrow=False)
                f.rect(x, 118, cw, 44, "f-box dark")
                f.text(x + cw / 2, 137, f"rank {n * 4 + i}", "f-lbl small inv", "middle")
                f.text(x + cw / 2, 154, f"cuda:{i}", "f-lbl small inv", "middle")
            else:
                f.rect(x, 118, cw, 44, "f-chip ghost")
    if step >= 3:
        sx, sy, sw, sh = frames[0] + 16, 222, 268, 44
        f.rect(sx, sy, sw, sh, "f-cell hot" if step in (3, 4, 5) else "f-box")
        outline(f, sx, sy, sw, sh)
        f.text(sx + sw / 2, sy + 19, "store at the master address", "f-lbl small", "middle")
        note = {3: "waiting for 8 processes", 4: "checking in", 5: "8 of 8: introductions made"}
        f.text(sx + sw / 2, sy + 37, note.get(step, "its work is done"), "f-lbl small", "middle")
    if step in (4, 5):
        for n in range(2):
            for x in xs[n]:
                hot_line(f, [(x + cw / 2, 162), (x + cw / 2, 192)], 2.2)
        hot_line(f, [(xs[0][0] + cw / 2, 192), (xs[1][3] + cw / 2, 192)], 2.2)
        hot_line(f, [(frames[0] + 150, 192), (frames[0] + 150, 222)], 2.2)
    if step >= 6:  # the network between the servers
        y = 110
        hot_line(f, [(frames[0] + 284, y), (frames[1] + 16, y)], 2.2)
        f.text(360, y - 8, "network", "f-lbl small", "middle")
    if step == 7:
        f.text(360, 196, "all-reduce", "f-lbl", "middle")
        f.wire([(frames[0] + 290, 204), (frames[1] + 10, 204)])
        f.wire([(frames[1] + 10, 212), (frames[0] + 290, 212)])
    return f


def animations(result) -> dict:
    return {"c16_rendezvous": [(rendezvous_frame(i), CAPTIONS[i]) for i in range(len(CAPTIONS))]}


# ---------------------------------------------------------------- code and output

SCRIPT = f"{DIR}/01_what_each_process_sees.py"
PANELS = {
    "c16_launch": ("c16_launch_flow", SCRIPT,
                   ("# 1. What the launcher wrote", "rows = [row.tolist()"),
                   {1: ['os.environ["'],
                    2: ["torch.device(", "set_device", "shown = ", "physical = "],
                    3: ["start = time", "init_process_group", "seconds = time"],
                    4: ["me = [", "mine = ", "rows = ", "all_gather"]},
                   "code-wide"),
}
LISTINGS = {
    "c16_two_nodes_sh": (f"{DIR}/two_nodes.sh", ("MASTER=127.0.0.1", "wait")),
    "c16_wait": (f"{DIR}/02_missing_node.py", ("command = [", "message = complaint")),
    "c16_traffic": (f"{DIR}/traffic.py", "per_step"),
    "c16_sbatch": (f"{DIR}/slurm_two_nodes.sbatch", ("#!/bin/bash", "01_what_each_process_sees")),
    "c16_resumable": (f"{DIR}/slurm_resumable.sbatch", ("requeue() {", "wait ")),
}
TWO = f"bash {DIR}/two_nodes.sh"
OUTPUTS = {
    "c16_one_node": ("a100", CH, "01_one_node", None, f"uv run torchrun --nproc_per_node=8 {SCRIPT}"),
    "c16_two_nodes": ("a100", CH, "01_two_nodes", None, f"{TWO} {SCRIPT}"),
    "c16_missing": ("a100", CH, "02_missing_node"),
    "c16_inside": ("a100", CH, "03_inside_the_server", None, f"{TWO} {DIR}/03_link_or_network.py"),
    "c16_network": ("a100", CH, "03_over_the_network", None,
                    f"{TWO} {DIR}/03_link_or_network.py separate-hosts"),
    "c16_rates": ("a100", CH, "04_cost_between_servers", ("measured, between", "400 Gb/s is")),
    "c16_cost": ("a100", CH, "04_cost_between_servers", ("computed, for", "over 400 Gb/s")),
}


# ---------------------------------------------------------------- numbers for the text

def ms(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def variables(result) -> dict:
    one = result("a100", CH, "01_one_node")
    two = result("a100", CH, "01_two_nodes")
    gone = result("a100", CH, "02_missing_node")
    inside = result("a100", CH, "03_inside_the_server")
    network = result("a100", CH, "03_over_the_network")
    cost = result("a100", CH, "04_cost_between_servers")
    rank5 = next(row for row in two["rows"] if row[0] == two["per_node"] + 1)
    key = lambda name: "n" + name.split()[0]  # noqa: E731
    methods = {}
    for short, name in (("dp", "data parallelism"), ("zero", "ZeRO stage 3"),
                        ("tp", "tensor parallelism"), ("pp", "pipeline parallelism")):
        m = cost["methods"][name]
        methods[short] = {"messages": m["messages"], "gb": f"{m['bytes'] / GB:.2f}",
                          "inside": ms(m["inside_ms"]),
                          **{key(n): ms(v) for n, v in m["network_ms"].items()},
                          "seconds_shown": f"{m['network_ms'][SHOWN_NETWORK] / 1000:.1f}"}
    dp, pp = cost["methods"]["data parallelism"], cost["methods"]["pipeline parallelism"]
    return {"c16": {
        "world": one["world"], "per_node": two["per_node"], "nodes": two["nodes"],
        "master": two["master"], "one_seconds": f"{one['seconds']:.1f}",
        "two_seconds": f"{two['seconds']:.1f}",
        "r5": {"rank": rank5[0], "node": rank5[1], "local": rank5[2], "gpu": rank5[3]},
        "last_gpu": max(row[3] for row in two["rows"]),
        "visible_0": two["environment_of_rank_0"]["CUDA_VISIBLE_DEVICES"],
        "gone": {"patience": gone["patience"], "processes": 2 * gone.get("per_node", 4), "waited": f"{gone['waited']:.0f}",
                 "script_lines": gone["script_lines"], "error_lines": gone["error_lines"],
                 "default": gone["default_patience"],
                 "default_minutes": gone["default_patience"] // 60},
        "path": {"inside_ms": ms(inside["seconds"] * 1000), "network_ms": ms(network["seconds"] * 1000),
                 "inside_rate": f"{inside['tensor_bytes'] / GB / inside['seconds']:.0f}",
                 "network_rate": f"{network['tensor_bytes'] / GB / network['seconds']:.1f}",
                 "times": f"{network['seconds'] / inside['seconds']:.0f}"},
        "inside": f"{cost['inside']:.0f}", "shown": SHOWN_NETWORK,
        "rate": {key(n): f"{v:.1f}" for n, v in cost["rates"].items()},
        "slower": {key(n): f"{cost['inside'] / v:.0f}" for n, v in cost["rates"].items()},
        "method": methods,
        "dp_over_pp": f"{dp['bytes'] / pp['bytes']:.0f}",
        "batch": cost["batch"], "tokens": f"{cost['tokens']:,}", "gpus": cost["gpus"],
        "billions": f"{cost['parameters'] / 1e9:.2f}", "layers": cost["layers"],
    }}
