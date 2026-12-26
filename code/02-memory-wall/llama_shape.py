"""A decoder-only transformer with the shape of a modern LLM, and its parameter count.

Weights are random and there is no data. This file answers questions about size and memory,
which depend on the shapes of the tensors and not on what the model has learned.

Letters: V vocabulary, D model width, L layers, H heads, F width of the feed-forward layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F_
from torch import nn


@dataclass
class Config:
    vocab: int = 32000  # V
    width: int = 2048  # D
    layers: int = 22  # L
    heads: int = 16  # H
    mlp: int = 5504  # F


def count_parameters(cfg: Config) -> int:
    """The parameter count, from the shape alone."""
    embedding = cfg.vocab * cfg.width  # one row of D numbers per token in the vocabulary
    attention = 4 * cfg.width * cfg.width  # W_Q, W_K, W_V and W_O, each D x D
    feed_forward = 3 * cfg.width * cfg.mlp  # three D x F matrices
    norms = 2 * cfg.width  # one scale vector before attention, one before feed-forward
    per_layer = attention + feed_forward + norms
    return embedding + cfg.layers * per_layer + cfg.width  # plus the final norm


class Norm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.scale


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        D, F = cfg.width, cfg.mlp
        self.heads = cfg.heads
        self.norm1, self.norm2 = Norm(D), Norm(D)
        self.W_q, self.W_k = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.W_v, self.W_o = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.gate, self.up = nn.Linear(D, F, bias=False), nn.Linear(D, F, bias=False)
        self.down = nn.Linear(F, D, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        h = self.norm1(x)
        split = lambda t: t.view(B, S, self.heads, D // self.heads).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.W_q(h)), split(self.W_k(h)), split(self.W_v(h))
        a = F_.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.W_o(a.transpose(1, 2).reshape(B, S, D))
        h = self.norm2(x)
        return x + self.down(F_.silu(self.gate(h)) * self.up(h))


class LlamaShape(nn.Module):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = Norm(cfg.width)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.embed.weight.T  # the output layer reuses the embedding


def training_bytes(parameters: int, weight: int = 4, gradient: int = 4, optimizer: int = 8) -> int:
    """Memory a training step holds for the model itself, before any activations.

    With 32-bit numbers and the Adam optimizer: 4 bytes for the weight, 4 for its gradient,
    and 8 for the two running averages Adam keeps for every weight.
    """
    return parameters * (weight + gradient + optimizer)
