"""Every diagram in the book. Each function returns a Fig; build.py writes them out."""

from __future__ import annotations

from bookkit.svg import Fig

GB = 2**30


def shape_demo() -> Fig:
    """How the book draws tensors: to scale, with coloured edges and one stack per head."""
    f = Fig(700, 210, "How tensors are drawn in this book")
    f.tensor(60, 60, "D", "S", "X")
    f.tensor(300, 96, "D", "1", "x")
    f.tensor(520, 70, "d", "S", "K", stack=True)
    f.text(60, 34, "one row per token", "f-lbl small mute")
    f.text(300, 34, "a single token", "f-lbl small mute")
    f.text(520, 34, "one copy per head", "f-lbl small mute")
    f.text(60, 196, "Tall means many tokens. Wide means many features. "
           "The colour of an edge is the colour of its letter.", "f-lbl small mute")
    return f


def cover() -> Fig:
    """The book in one picture: one batch is split over many GPUs to train one model."""
    f = Fig(720, 250, "One batch of data is split across many GPUs that together train one model")
    rows = [34, 84, 134, 184]
    f.tag(20, 4, "one batch, split")
    f.tag(700, 4, "one model, kept in step", "end")
    f.rect(520, 58, 180, 140, "f-box dark")
    f.text(610, 124, "one model", "f-lbl head inv", "middle")
    f.text(610, 146, "the same on every GPU", "f-lbl small inv", "middle")
    f.rect(322, 34, 16, 178, "f-cell hot")
    for i, y in enumerate(rows):
        port = 80 + i * 32
        for c in range(5):
            f.rect(20 + c * 18, y + 7, 14, 14, "f-cell cached")
        f.wire([(114, y + 14), (148, y + 14)])
        f.rect(150, y, 90, 28, "f-chip")
        f.text(195, y + 19, f"GPU {i}", "f-lbl small", "middle")
        f.wire([(240, y + 14), (321, y + 14)])
        f.wire([(338, y + 14), (440, y + 14), (470, port), (519, port)])
    f.text(330, 230, "the marigold bar is the network: gradients cross it on every step",
           "f-lbl small mute", "middle")
    return f


def cluster_map(inventory: dict, links: dict) -> Fig:
    """The GPUs of one machine, the direct links between them, and the slower path to the host."""
    n = len(inventory["gpus"])
    bw, gap, x0 = 70, 12, 30
    width = x0 * 2 + n * bw + (n - 1) * gap
    f = Fig(width, 290, "How the GPUs of one machine are wired")
    kind = (inventory["link_kinds"] or ["no link"])[0]
    f.rect(x0, 54, width - 2 * x0, 22, "f-cell hot")
    f.text(width / 2, 40, f"{kind}: every pair of GPUs is joined directly, "
           f"{links['gpu_to_gpu']:.0f} GB/s", "f-lbl", "middle")
    for i in range(n):
        x = x0 + i * (bw + gap)
        f.wire([(x + bw / 2, 76), (x + bw / 2, 108)], arrow=False)
        f.rect(x, 108, bw, 50, "f-box dark")
        f.text(x + bw / 2, 138, f"GPU {i}", "f-lbl inv", "middle")
        f.wire([(x + bw / 2, 158), (x + bw / 2, 214)], arrow=False)
    f.rect(x0, 214, width - 2 * x0, 44, "f-box soft")
    f.text(width / 2, 241, "host: processor and main memory, reached over PCIe at about "
           f"{links['host_to_gpu']:.0f} GB/s", "f-lbl", "middle")
    f.text(x0, 280, f"{inventory['gpus'][0]['name']}, {inventory['gpus'][0]['memory_gb']:.0f} GB each",
           "f-lbl small mute")
    return f


def matrix(values: list[list], label: str) -> Fig:
    """A table of measured numbers, one cell per sender and receiver."""
    n, cell, x0, y0 = len(values), 62, 70, 44
    f = Fig(x0 + n * cell + 20, y0 + n * cell + 34, label)
    f.text(x0 + n * cell / 2, 14, "receiving GPU", "f-lbl small mute", "middle")
    for j in range(n):
        f.text(x0 + j * cell + cell / 2, 34, str(j), "f-tick strong", "middle")
    for i in range(n):
        f.text(x0 - 12, y0 + i * cell + cell / 2 + 4, str(i), "f-tick strong", "end")
        for j in range(n):
            v = values[i][j]
            f.rect(x0 + j * cell, y0 + i * cell, cell, cell, "f-cell mask" if v is None else "f-cell cached")
            f.text(x0 + j * cell + cell / 2, y0 + i * cell + cell / 2 + 4,
                   "" if v is None else f"{v:.0f}", "f-tick strong", "middle")
    f.text(16, y0 + n * cell / 2, "sending GPU", "f-lbl small mute", "middle")
    f.o[-1] = f.o[-1].replace("<text ", f'<text transform="rotate(-90 16 {y0 + n * cell / 2:g})" ', 1)
    f.text(x0, y0 + n * cell + 22, "GB per second", "f-lbl small mute")
    return f


def flow(label: str, steps: list[tuple[str, str]], loop: tuple[int, int] | None = None) -> Fig:
    """A vertical run of numbered steps. loop=(i, j) draws a repeat arrow from step j to i."""
    bw, bh, gap, x = 270, 56, 28, 50
    f = Fig(410, 24 + len(steps) * (bh + gap), label)
    centres = []
    for i, (title, sub) in enumerate(steps):
        y = 16 + i * (bh + gap)
        centres.append(y + bh / 2)
        with f.step(i + 1):
            f.box(x, y, bw, bh, title, sub, big=True)
            f.badge(x - 26, y + bh / 2, i + 1)
        if i < len(steps) - 1:
            f.wire([(x + bw / 2, y + bh), (x + bw / 2, y + bh + gap - 1)])
    if loop:
        a, b = centres[loop[0] - 1], centres[loop[1] - 1]
        f.wire([(x + bw, b), (x + bw + 30, b), (x + bw + 30, a), (x + bw + 1, a)])
        f.text(x + bw + 38, (a + b) / 2 + 4, "repeat", "f-lbl")
    return f


def bytes_per_parameter() -> Fig:
    """Where the sixteen bytes go."""
    parts = [("4", "the weight"), ("4", "its gradient"), ("4", "Adam: running average"),
             ("4", "Adam: average of squares")]
    bw, gap, x0 = 150, 26, 14
    f = Fig(x0 * 2 + len(parts) * bw + (len(parts) - 1) * gap, 150,
            "Sixteen bytes of training memory for every parameter")
    for i, (value, caption) in enumerate(parts):
        x = x0 + i * (bw + gap)
        f.rect(x, 20, bw, 60, "f-box" if i < 2 else "f-box soft")
        f.text(x + bw / 2, 58, value, "f-lbl big", "middle")
        f.text(x + bw / 2, 98, caption, "f-lbl small", "middle")
        if i < len(parts) - 1:
            f.text(x + bw + gap / 2, 58, "+", "f-lbl big", "middle")
    f.text(x0, 136, "= 16 bytes for every parameter, held for the whole run", "f-lbl")
    return f


def memory_bar(step: dict) -> Fig:
    """The four things a training step holds, drawn to scale from the measurement."""
    parts = [("weights", step["weights"], "f-cell"), ("gradients", step["gradients"], "f-cell"),
             ("optimizer", step["optimizer"], "f-cell mask"),
             ("activations", step["activations"], "f-cell hot")]
    total = sum(v for _, v, _ in parts)
    x0, w, y = 20, 680, 70
    f = Fig(720, 190, "What a training step holds in GPU memory")
    x = x0
    fixed_end = x0
    for name, value, cls in parts:
        seg = w * value / total
        f.rect(x, y, seg, 50, cls)
        f.o.append(f'<rect x="{x:g}" y="{y}" width="{seg:g}" height="50" fill="none" stroke="var(--ink)" stroke-width="1.4"/>')
        f.text(x + seg / 2, y + 22, name, "f-lbl", "middle")
        f.text(x + seg / 2, y + 40, f"{value / GB:.1f} GB", "f-tick strong", "middle")
        x += seg
        if name == "optimizer":
            fixed_end = x
    for a, b, text in ((x0, fixed_end, "decided by the size of the model: 16 bytes per parameter"),
                       (fixed_end, x0 + w, "decided by the batch")):
        f.o.append(f'<path d="M{a + 2:g},{y - 8} V{y - 16} H{b - 2:g} V{y - 8}" class="f-wire"/>')
        f.text((a + b) / 2, y - 26, text, "f-lbl small", "middle")
    f.text(x0, y + 82, f"Measured on a model of {step['parameters'] / 1e9:.2f} billion parameters, "
           f"with a batch of {step['batch']} sequences of {step['tokens']:,} tokens",
           "f-lbl small mute")
    return f
