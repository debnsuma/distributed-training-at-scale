"""Fast checks that need no GPU."""

import pytest
import torch

from llama_shape import Config, LlamaShape, count_parameters, training_bytes


@pytest.mark.parametrize("cfg", [
    Config(vocab=100, width=32, layers=1, heads=4, mlp=48),
    Config(vocab=257, width=64, layers=3, heads=8, mlp=176),
])
def test_formula_matches_the_real_model(cfg):
    model = LlamaShape(cfg)
    assert sum(p.numel() for p in model.parameters()) == count_parameters(cfg)


def test_model_runs_and_returns_one_row_of_scores_per_token():
    cfg = Config(vocab=100, width=32, layers=2, heads=4, mlp=48)
    logits = LlamaShape(cfg)(torch.randint(0, 100, (2, 7)))
    assert logits.shape == (2, 7, 100)


def test_sixteen_bytes_per_parameter():
    assert training_bytes(1_000) == 16_000
    assert training_bytes(8_000_000_000) == 128_000_000_000
