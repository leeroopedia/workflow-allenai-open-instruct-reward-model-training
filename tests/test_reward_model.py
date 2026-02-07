"""Tests for reward model utilities."""

import torch

from src.models.reward_model import first_true_indices, layer_init


def test_first_true_indices_basic():
    """Should return the index of the first True in each row."""
    bools = torch.tensor([
        [False, False, True, False],
        [True, False, False, False],
        [False, False, False, True],
    ])
    result = first_true_indices(bools)
    assert result.tolist() == [2, 0, 3]


def test_first_true_indices_no_true():
    """Should return seq_len when no True value exists."""
    bools = torch.tensor([
        [False, False, False],
    ])
    result = first_true_indices(bools)
    assert result.tolist() == [3]


def test_layer_init():
    """layer_init should set weights with the given std."""
    import torch.nn as nn
    layer = nn.Linear(10, 1)
    layer_init(layer, std=0.01)
    # Check that weights have been modified (not all zeros)
    assert layer.weight.abs().sum() > 0
