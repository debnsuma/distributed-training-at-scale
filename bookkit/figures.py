"""Every diagram in the book. Each function returns a Fig; build.py writes them out."""

from __future__ import annotations

from bookkit.svg import Fig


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
