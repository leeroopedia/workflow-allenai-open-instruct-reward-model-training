"""Tests for the preference data collator."""

import torch

from src.data.collator import PreferenceCollator, CHOSEN_INPUT_IDS_KEY, REJECTED_INPUT_IDS_KEY


def test_collator_pads_to_max_length():
    """Collator should pad all sequences to the longest in the batch."""
    collator = PreferenceCollator(pad_token_id=0)
    batch = [
        {CHOSEN_INPUT_IDS_KEY: [1, 2, 3], REJECTED_INPUT_IDS_KEY: [4, 5]},
        {CHOSEN_INPUT_IDS_KEY: [6, 7, 8, 9], REJECTED_INPUT_IDS_KEY: [10, 11, 12]},
    ]

    result = collator(batch)

    assert result[CHOSEN_INPUT_IDS_KEY].shape == (2, 4)
    assert result[REJECTED_INPUT_IDS_KEY].shape == (2, 4)

    # Check padding
    assert result[CHOSEN_INPUT_IDS_KEY][0].tolist() == [1, 2, 3, 0]
    assert result[REJECTED_INPUT_IDS_KEY][0].tolist() == [4, 5, 0, 0]


def test_collator_preserves_content():
    """Collator should not alter the original token IDs."""
    collator = PreferenceCollator(pad_token_id=0)
    batch = [
        {CHOSEN_INPUT_IDS_KEY: [1, 2, 3], REJECTED_INPUT_IDS_KEY: [4, 5, 6]},
    ]

    result = collator(batch)

    assert result[CHOSEN_INPUT_IDS_KEY][0].tolist() == [1, 2, 3]
    assert result[REJECTED_INPUT_IDS_KEY][0].tolist() == [4, 5, 6]


def test_collator_output_types():
    """Collator should return torch.long tensors."""
    collator = PreferenceCollator(pad_token_id=0)
    batch = [
        {CHOSEN_INPUT_IDS_KEY: [1, 2], REJECTED_INPUT_IDS_KEY: [3, 4]},
    ]

    result = collator(batch)

    assert result[CHOSEN_INPUT_IDS_KEY].dtype == torch.long
    assert result[REJECTED_INPUT_IDS_KEY].dtype == torch.long
