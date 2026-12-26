"""Chapter 10, expert parallelism: figures, the animation, code panels and numbers."""

from __future__ import annotations

from bookkit import charts
from bookkit.figures import flow
from bookkit.svg import Fig

CH = "10-expert-parallelism"
GB = 2**30
GPUS = (2, 4, 8)


# ------------------------------------------------------------------------------------------
# Pictures
# ------------------------------------------------------------------------------------------

def dense_vs_moe() -> Fig:
    """One feed-forward network for every token, against a router and four experts."""
    f = Fig(760, 300, "A dense feed-forward layer beside a mixture-of-experts layer")
    # left: the dense layer
    f.tag(20, 14, "dense layer")
    f.box(40, 70, 90, 40, "a token")
    f.wire([(130, 90), (178, 90)])
    f.rect(180, 50, 150, 190, "f-cell hot")
    f.rect(180, 50, 150, 190, "f-chip ghost")
    f.text(255, 136, "feed-forward", "f-lbl", "middle")
    f.text(255, 156, "3 * D * F", "f-mono", "middle")
    f.text(255, 176, "parameters", "f-lbl small", "middle")
    f.text(185, 262, "every token uses all of it", "f-lbl small mute")
    # right: the mixture
    f.tag(400, 14, "mixture of experts")
    f.box(400, 70, 90, 40, "a token")
    f.wire([(445, 110), (445, 148)])
    f.box(400, 150, 90, 40, "router")
    f.text(445, 210, "scores all 4,", "f-lbl small mute", "middle")
    f.text(445, 226, "keeps the top 2", "f-lbl small mute", "middle")
    for e in range(4):
        y = 50 + e * 50
        used = e in (0, 2)
        f.rect(570, y, 160, 40, "f-chip hot" if used else "f-chip")
        f.text(650, y + 18, f"expert {e}", "f-lbl", "middle")
        f.text(650, y + 34, "3 * D * F", "f-tick strong" if used else "f-tick", "middle")
        if used:
            f.wire([(490, 170), (530, 170), (530, y + 20), (569, y + 20)])
    f.text(570, 262, "this token uses 2 of the 4", "f-lbl small mute")
    f.text(20, 288, "Marigold is the arithmetic done for one token.", "f-lbl small mute")
    return f


def routing_table(r: dict) -> Fig:
    """The tiny example: every score, with the two each token keeps in marigold."""
    N, E = r["tokens"], r["experts"]
    cw, ch, x0, y0 = 104, 30, 70, 56
    f = Fig(x0 + E * cw + 190, y0 + N * ch + 62, "The router's scores for eight tokens and four experts")
    f.text(x0 + E * cw / 2, 18, "score the router gives each expert", "f-lbl small mute", "middle")
    for e in range(E):
        f.text(x0 + e * cw + cw / 2, 44, f"E{e}", "f-tick strong", "middle")
    f.text(x0 + E * cw + 18, 44, "shares in the answer", "f-tick strong")
    for t in range(N):
        y = y0 + t * ch
        f.text(x0 - 12, y + ch / 2 + 4, f"t{t}", "f-tick strong", "end")
        for e in range(E):
            hot = e in r["chosen"][t]
            f.rect(x0 + e * cw, y, cw, ch, "f-cell hot" if hot else "f-cell")
            f.text(x0 + e * cw + cw / 2, y + ch / 2 + 4, f"{r['scores'][t][e]:+.2f}",
                   "f-tick strong" if hot else "f-tick", "middle")
        pairs = sorted(zip(r["chosen"][t], r["share"][t], strict=True))
        f.text(x0 + E * cw + 18, y + ch / 2 + 4,
               "   ".join(f"E{e} {s:.2f}" for e, s in pairs), "f-tick")
    y = y0 + N * ch
    f.line(x0, y + 10, x0 + E * cw, y + 10, "f-axis")
    f.text(x0 - 12, y + 32, "visits", "f-tick strong", "end")
    for e in range(E):
        f.text(x0 + e * cw + cw / 2, y + 32, str(r["per_expert"][e]), "f-lbl head", "middle")
    f.text(x0 + E * cw + 18, y + 32, f"{N} tokens * {r['top_k']} = {N * r['top_k']} visits", "f-tick")
    f.text(x0, y + 54, "A marigold cell is a visit: that token goes to that expert.", "f-lbl small mute")
    return f


def send_matrix(r: dict) -> Fig:
    """Rows each GPU sends to each other GPU in the tiny example."""
    m, n = r["matrix"], r["gpus"]
    cell, x0, y0 = 70, 150, 66
    f = Fig(x0 + n * cell + 190, y0 + n * cell + 84, "Rows sent between every pair of GPUs in the all-to-all")
    f.text(x0 + n * cell / 2, 16, "GPU that receives", "f-lbl small mute", "middle")
    for j in range(n):
        f.text(x0 + j * cell + cell / 2, 38, f"GPU {j}", "f-tick strong", "middle")
        f.text(x0 + j * cell + cell / 2, 54, f"holds E{j}", "f-tick", "middle")
    for i in range(n):
        yc = y0 + i * cell + cell / 2
        f.text(x0 - 12, yc - 3, f"GPU {i}", "f-tick strong", "end")
        f.text(x0 - 12, yc + 13, f"has t{2 * i}, t{2 * i + 1}", "f-tick", "end")
        for j in range(n):
            v = m[i][j]
            cls = "f-cell mask" if v == 0 else "f-cell" if i == j else "f-cell hot"
            f.rect(x0 + j * cell, y0 + i * cell, cell, cell, cls)
            f.text(x0 + j * cell + cell / 2, yc + 6, str(v), "f-lbl head", "middle")
        f.text(x0 + n * cell + 14, yc + 4, f"sends {sum(m[i])}", "f-tick")
    y = y0 + n * cell
    for j in range(n):
        f.text(x0 + j * cell + cell / 2, y + 22, f"gets {r['arrive'][j]}", "f-tick strong", "middle")
    f.text(16, y0 + n * cell / 2, "GPU that sends", "f-lbl small mute", "middle")
    f.o[-1] = f.o[-1].replace("<text ", f'<text transform="rotate(-90 16 {y0 + n * cell / 2:g})" ', 1)
    f.swatch(x0, y + 54, "f-cell hot", "crosses to another GPU")
    f.swatch(x0 + 220, y + 54, "f-cell", "stays at home")
    f.text(x0, y + 76, "Each number is a count of rows, one row for one visit.", "f-lbl small mute")
    return f


def balance_chart(b: dict) -> Fig:
    """Visits per expert after training: one pair of bars for each expert."""
    without, with_ = b["runs"][0]["after"], b["runs"][1]["after"]
    ymax = charts.nice_max(max(without + with_))
    f, (x0, x1, y0, y1) = charts._frame("Visits each expert receives after training", "visits from one batch",
                                        "expert", ymax)
    slot = (x1 - x0) / len(without)
    for e, pair in enumerate(zip(without, with_, strict=True)):
        for i, (v, cls) in enumerate(zip(pair, ("f-bar ink", "f-bar"), strict=True)):
            bh = (y0 - y1) * v / ymax
            f.rect(x0 + e * slot + slot * (0.18 + 0.34 * i), y0 - bh, slot * 0.3, bh, cls)
        f.text(x0 + e * slot + slot / 2, y0 + 18, f"E{e}", "f-tick", "middle")
    even = y0 - (y0 - y1) * b["even"] / ymax
    f.line(x0, even, x1, even, "f-axis")
    f.swatch(x0 + 190, 18, "f-bar ink", "without the balance loss")
    f.swatch(x0 + 420, 18, "f-bar", "with it")
    return f


def scaling_memory(dense: dict, runs: dict) -> Fig:
    labels = ["1 GPU"] + [f"{g} GPUs" for g in GPUS]
    values = [dense["state"] / GB] + [runs[g]["state"] / GB for g in GPUS]
    return charts.bar_chart("Memory each GPU holds for the model as the experts are dealt out",
                            labels, values, "GB held on each GPU", "GPUs sharing the experts",
                            fmt="{:.2f}")


# ------------------------------------------------------------------------------------------
# The animation: one all-to-all out, one back
# ------------------------------------------------------------------------------------------

CAPTIONS = [
    "Four GPUs. Each starts with two tokens and holds one of the four experts.",
    "Each GPU routes its own tokens: the router names two experts for every token.",
    "Each GPU lines up one copy per visit, in the order of the GPU that holds the expert.",
    "All-to-all: every copy crosses to the GPU that holds its expert. The loads are uneven.",
    "Each expert works through whatever arrived. No GPU is talking during this step.",
    "All-to-all in reverse: every answer returns to the slot its copy left from.",
    "Each GPU mixes the two answers of each token by their shares. Every token is home.",
]


def visits_of(r: dict, gpu: int) -> list[tuple[int, int]]:
    """(token, expert) for each visit that starts on one GPU, in the order it is sent."""
    mine = r["tokens"] // r["gpus"]
    pairs = [(t, e) for t in range(gpu * mine, (gpu + 1) * mine) for e in r["chosen"][t]]
    return sorted(pairs, key=lambda p: p[1])  # stable: grouped by expert, so by destination


def frame(r: dict, step: int) -> Fig:
    """One moment of the exchange. Everything that does not change stays where it is."""
    G = r["gpus"]
    col, gap, x0 = 170, 14, 16
    f = Fig(x0 * 2 + G * col + (G - 1) * gap, 372, "Tokens travel to their experts and back")
    cw, ch = 74, 22
    arrivals: dict[int, list[int]] = {g: [] for g in range(G)}
    for g in range(G):
        for t, e in visits_of(r, g):
            arrivals[e // (r["experts"] // G)].append(t)
    for g in range(G):
        x = x0 + g * (col + gap)
        f.rect(x, 8, col, 356, "f-panel")
        f.text(x + col / 2, 28, f"GPU {g}", "f-lbl head", "middle")
        # the tokens, at home
        f.text(x + 10, 50, "tokens", "f-lbl small mute")
        mine = r["tokens"] // G
        for i in range(mine):
            t = g * mine + i
            cx = x + 10 + i * (cw + 4)
            f.rect(cx, 56, cw, ch, "f-cell cached" if step == 6 else "f-cell")
            f.text(cx + cw / 2, 56 + 15, f"t{t}" + (" done" if step == 6 else ""), "f-tick strong", "middle")
            if step >= 1:
                picks = " ".join(f"E{e}" for e in sorted(r["chosen"][t]))
                f.text(cx + cw / 2, 94, picks, "f-tick strong" if step == 1 else "f-tick", "middle")
        # the copies waiting to leave, and later the answers that came back
        f.text(x + 10, 116, "one slot per visit", "f-lbl small mute")
        for i, (t, e) in enumerate(visits_of(r, g)):
            cx, cy = x + 10 + (i % 2) * (cw + 4), 122 + (i // 2) * (ch + 4)
            cls = {2: "f-cell", 5: "f-cell hot"}.get(step, "f-chip ghost")
            f.rect(cx, cy, cw, ch, cls)
            if step in (2, 5):
                f.text(cx + cw / 2, cy + 15, f"t{t} to E{e}" if step == 2 else f"E{e} on t{t}",
                       "f-tick strong", "middle")
        # the expert and what has arrived for it
        f.rect(x + 6, 200, col - 12, 156, "f-box")
        f.text(x + col / 2, 220, f"expert E{g}", "f-lbl", "middle")
        for i, t in enumerate(arrivals[g]):
            cx, cy = x + 10 + (i % 2) * (cw + 4), 232 + (i // 2) * (ch + 4)
            if step in (3, 4):
                f.rect(cx, cy, cw, ch, "f-cell hot" if step == 3 else "f-cell cached")
                f.text(cx + cw / 2, cy + 15, f"t{t}" if step == 3 else f"E{g} on t{t}",
                       "f-tick strong", "middle")
        if step in (3, 4):
            f.text(x + col / 2, 346, f"{len(arrivals[g])} row" + ("s" if len(arrivals[g]) != 1 else ""), "f-tick", "middle")
    net_y = 176  # drawn last, so the band runs across every GPU
    f.rect(x0, net_y, G * col + (G - 1) * gap, 16, "f-cell hot" if step in (3, 5) else "f-cell mask")
    f.text(x0 + (G * col + (G - 1) * gap) / 2, net_y + 12,
           {3: "all-to-all: copies go out", 5: "all-to-all: answers come back"}.get(step, "links between the GPUs"),
           "f-tick strong" if step in (3, 5) else "f-tick", "middle")
    return f


# ------------------------------------------------------------------------------------------
# What the build collects
# ------------------------------------------------------------------------------------------

def load(result):
    tiny = result("a100", CH, "01_routing")
    single = result("a100", CH, "02_moe_vs_dense")
    same = {g: result("a100", CH, f"03_same_answer_g{g}") for g in (2, 8)}
    runs = {g: result("a100", CH, f"04_expert_parallel_g{g}") for g in GPUS}
    skew = result("a100", CH, "05_imbalance_g8")
    return tiny, single, same, runs, skew


def figures(result) -> dict:
    tiny, single, _, runs, skew = load(result)
    balance = result("a100", CH, "06_balance_loss")
    dense, mixture, wide = single["rows"]
    names = ["dense", "mixture of experts", f"dense, {single['experts']} times wider"]
    last = skew["rows"][-1]
    return {
        "c10_dense_vs_moe": dense_vs_moe(),
        "c10_routing": routing_table(tiny),
        "c10_memory": charts.bar_chart(
            "Memory held for weights, gradients and optimizer state", names,
            [m["state"] / GB for m in (dense, mixture, wide)], "GB held", "model", fmt="{:.2f}"),
        "c10_step": charts.bar_chart(
            "Time of one training step on one GPU", names,
            [m["step_ms"] for m in (dense, mixture, wide)], "ms per step", "model"),
        "c10_send_matrix": send_matrix(tiny),
        "c10_flow": flow("One expert-parallel layer, on every GPU at once", [
            ("Route", "each GPU scores its own tokens"),
            ("Count", "who sends how many rows to whom"),
            ("Exchange", "rows travel to their experts"),
            ("Compute", "each expert runs on its arrivals"),
            ("Exchange back", "answers return to their slots"),
            ("Mix", "weighted sum, token by token")]),
        "c10_scaling_memory": scaling_memory(mixture, runs),
        "c10_scaling_time": charts.line_chart(
            "Step time as GPUs and tokens grow together", ["1"] + [str(g) for g in GPUS],
            [("whole step", [mixture["step_ms"]] + [runs[g]["step_ms"] for g in GPUS], "a"),
             ("in the exchanges", [0.0] + [runs[g]["exchange_ms"] for g in GPUS], "b")],
            "ms per step", "GPUs, each with the same number of tokens"),
        "c10_skew_visits": charts.bar_chart(
            f"Visits each GPU must serve when the router is tilted by {last['tilt']:g}",
            [f"GPU {g}" for g in range(skew["gpus"])], last["per_gpu"],
            "visits in the first layer", "GPU, each holding one expert"),
        "c10_balance": balance_chart(balance),
        "c10_skew_time": charts.line_chart(
            "Step time as the router favours one expert",
            [f"{row['tilt']:g}" for row in skew["rows"]],
            [("step", [row["step_ms"] for row in skew["rows"]], "a")],
            "ms per step", "tilt added to the score of expert 0"),
    }


def animations(result) -> dict:
    tiny = result("a100", CH, "01_routing")
    return {"c10_exchange": [(frame(tiny, i), caption) for i, caption in enumerate(CAPTIONS)]}


_DIR = "code/10-expert-parallelism"
PANELS = {
    "c10_layer": ("c10_flow", f"{_DIR}/expert_parallel.py", "ExpertParallelLayer.forward",
                  {1: ["h = self.norm(x)", "chosen, share = route", "token, expert, share = plan"],
                   2: ["home = expert //", "leaving = torch.bincount", "ones = [1]",
                       "told = all_to_all", "leaving, arriving = "],
                   3: ["sent = h[token]", "wanted = all_to_all", "rows = Exchange.apply"],
                   4: ["order = wanted.argsort", "local = wanted", "counts = torch.bincount",
                       "counts = counts.tolist()", "out = run_each", "out = out[order.argsort()]"],
                   5: ["back = Exchange.apply"],
                   6: ["mixed = torch.zeros_like", "mixed.index_add_", "return x + mixed"]},
                  "code-wide"),
}

LISTINGS = {
    "c10_count": (f"{_DIR}/moe.py", "count_parameters"),
    "c10_route": (f"{_DIR}/moe.py", "route"),
    "c10_moe_forward": (f"{_DIR}/moe.py", "MoELayer.forward"),
    "c10_exchange": (f"{_DIR}/expert_parallel.py", ("class Exchange", "ctx.arriving, ctx.leaving), None, None")),
    "c10_all_to_all": (f"{_DIR}/expert_parallel.py", "all_to_all"),
    "c10_balance_loss": (f"{_DIR}/moe.py", "balance_loss"),
    "c10_watched": (f"{_DIR}/04_expert_parallel.py", "watched"),
}

OUTPUTS = {
    "c10_routing": ("a100", CH, "01_routing"),
    "c10_dense": ("a100", CH, "02_moe_vs_dense"),
    "c10_same_g8": ("a100", CH, "03_same_answer_g8", None,
                    f"uv run torchrun --nproc_per_node=8 {_DIR}/03_same_answer.py"),
    "c10_ep_g2": ("a100", CH, "04_expert_parallel_g2", None,
                  f"uv run torchrun --nproc_per_node=2 {_DIR}/04_expert_parallel.py"),
    "c10_ep_g8": ("a100", CH, "04_expert_parallel_g8", None,
                  f"uv run torchrun --nproc_per_node=8 {_DIR}/04_expert_parallel.py"),
    "c10_balance": ("a100", CH, "06_balance_loss"),
    "c10_skew": ("a100", CH, "05_imbalance_g8", None,
                 f"uv run torchrun --nproc_per_node=8 {_DIR}/05_imbalance.py"),
}


def variables(result) -> dict:
    tiny, single, same, runs, skew = load(result)
    bal = result("a100", CH, "06_balance_loss")
    dense, mixture, wide = single["rows"]
    link = result("a100", "01-cluster", "02_link_bandwidth")["gpu_to_gpu"]
    one = 3 * single["width"] * single["inner"]
    N = single["tokens"]
    busiest = max(range(tiny["experts"]), key=lambda e: tiny["per_expert"][e])
    quietest = min(range(tiny["experts"]), key=lambda e: tiny["per_expert"][e])
    crossing = sum(v for i, row in enumerate(tiny["matrix"]) for j, v in enumerate(row) if i != j)

    def model(m):
        return {"parameters": f"{m['parameters'] / 1e6:.1f}", "state": f"{m['state'] / GB:.2f}",
                "formula": f"{m['parameters'] * 16 / GB:.2f}", "peak": f"{m['peak'] / GB:.1f}",
                "step": f"{m['step_ms']:.0f}"}

    def run(g):
        r = runs[g]
        return {
            "experts_each": single["experts"] // g, "held": f"{r['held'] / 1e6:.1f}",
            "state": f"{r['state'] / GB:.2f}", "formula": f"{r['held'] * 16 / GB:.2f}",
            "peak": f"{r['peak'] / GB:.1f}", "step": f"{r['step_ms']:.0f}",
            "tokens": f"{r['tokens_per_gpu'] * g:,}",
            "speedup": f"{r['tokens_per_gpu'] * g / r['step_ms'] / (N / mixture['step_ms']):.1f}",
            "exchange": f"{r['exchange_ms']:.0f}",
            "exchange_share": f"{100 * r['exchange_ms'] / r['watched_ms']:.0f}",
            "crossing": f"{r['crossing'] / GB:.2f}",
            "crossing_each": f"{r['crossing'] / g / GB:.2f}",
            "wire_ms": f"{r['crossing'] / g / GB / link * 1000:.1f}",
        }

    rows = skew["rows"]
    even, worst = rows[0], rows[-1]

    def tilt(row):
        fair = sum(row["per_gpu"]) / len(row["per_gpu"])
        return {"tilt": f"{row['tilt']:g}", "expert0": f"{row['per_gpu'][0]:,}",
                "share": f"{100 * row['per_gpu'][0] / sum(row['per_gpu']):.0f}",
                "busiest": f"{max(row['per_gpu']) / fair:.1f}",
                "peak": f"{max(row['peaks_gb']):.1f}", "quiet_peak": f"{min(row['peaks_gb']):.1f}",
                "step": f"{row['step_ms']:.0f}",
                "slower": f"{row['step_ms'] / even['step_ms']:.1f}"}

    return {"c10": {
        "tiny": {
            "tokens": tiny["tokens"], "experts": tiny["experts"], "top_k": tiny["top_k"],
            "visits": tiny["tokens"] * tiny["top_k"], "gpus": tiny["gpus"],
            "parameters": f"{tiny['parameters']:,}", "expert": f"{tiny['expert_parameters']:,}",
            "used": f"{tiny['top_k'] * tiny['expert_parameters']:,}",
            "busiest": f"E{busiest}", "busiest_visits": tiny["per_expert"][busiest],
            "quietest": f"E{quietest}", "quietest_visits": tiny["per_expert"][quietest],
            "fair": tiny["tokens"] * tiny["top_k"] // tiny["experts"],
            "crossing": crossing, "staying": tiny["tokens"] * tiny["top_k"] - crossing,
            "t0_first": f"E{sorted(tiny['chosen'][0])[0]}", "t0_second": f"E{sorted(tiny['chosen'][0])[1]}",
        },
        "width": f"{single['width']:,}", "inner": f"{single['inner']:,}", "experts": single["experts"],
        "top_k": single["top_k"], "layers": single["layers"], "tokens": f"{N:,}",
        "expert_m": f"{one / 1e6:.1f}",
        "row_kb": f"{single['width'] * 4 * 4 / 1024:.0f}",
        "dense": model(dense), "mixture": model(mixture), "wide": model(wide),
        "param_ratio": f"{mixture['parameters'] / dense['parameters']:.1f}",
        "state_ratio": f"{mixture['state'] / dense['state']:.1f}",
        "step_ratio": f"{mixture['step_ms'] / dense['step_ms']:.1f}",
        "wide_step_ratio": f"{wide['step_ms'] / dense['step_ms']:.1f}",
        "link": f"{link:.0f}",
        "check": f"{max(s['largest'] for s in same.values()):.0e}",
        **{f"g{g}": run(g) for g in GPUS},
        "even": tilt(even), "worst": tilt(worst),
        "even_visits": f"{skew['even']:,}", "skew_gpus": skew["gpus"],
        "balance": {
            "alpha": f"{bal['runs'][1]['alpha']:g}", "steps": bal["steps"], "even": f"{bal['even']:,}",
            "tokens": f"{bal['tokens']:,}", "experts": bal["experts"],
            "start_max": f"{max(bal['runs'][0]['before']):,}",
            "start_min": f"{min(bal['runs'][0]['before']):,}",
            "without_max": f"{max(bal['runs'][0]['after']):,}",
            "without_ratio": f"{max(bal['runs'][0]['after']) / bal['even']:.1f}",
            "without_idle": sum(v < bal["even"] / 10 for v in bal["runs"][0]["after"]),
            "with_max": f"{max(bal['runs'][1]['after']):,}", "with_min": f"{min(bal['runs'][1]['after']):,}",
            "with_ratio": f"{max(bal['runs'][1]['after']) / bal['even']:.2f}",
            "without_penalty": f"{bal['runs'][0]['penalty']:.1f}",
            "with_penalty": f"{bal['runs'][1]['penalty']:.1f}",
        },
    }}
