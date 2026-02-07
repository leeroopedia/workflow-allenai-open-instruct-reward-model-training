"""
Data collator for preference datasets.

Pads chosen and rejected sequences to equal length within a batch and
produces the tensors needed for reward model forward passes.
"""

import torch
from torch.nn.utils.rnn import pad_sequence

CHOSEN_INPUT_IDS_KEY = "chosen_input_ids"
REJECTED_INPUT_IDS_KEY = "rejected_input_ids"


class PreferenceCollator:
    """Collates preference pairs into padded batches.

    For each batch, pads both chosen and rejected sequences to the same
    length (the maximum across all sequences in the batch) using the
    specified pad token ID.

    Args:
        pad_token_id: Token ID to use for padding.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        """Collate a list of preference examples into a batch.

        Args:
            batch: List of dicts, each containing 'chosen_input_ids' and
                'rejected_input_ids' as lists of token IDs.

        Returns:
            Dictionary with padded 'chosen_input_ids' and 'rejected_input_ids'
            tensors of shape (batch_size, max_seq_len).
        """
        chosen_ids = [torch.tensor(item[CHOSEN_INPUT_IDS_KEY], dtype=torch.long) for item in batch]
        rejected_ids = [torch.tensor(item[REJECTED_INPUT_IDS_KEY], dtype=torch.long) for item in batch]

        # Pad all sequences to the same length (max across chosen and rejected)
        all_seqs = chosen_ids + rejected_ids
        max_len = max(seq.size(0) for seq in all_seqs)

        def pad_to_length(seqs: list[torch.Tensor], length: int) -> torch.Tensor:
            padded = []
            for seq in seqs:
                padding = torch.full((length - seq.size(0),), self.pad_token_id, dtype=torch.long)
                padded.append(torch.cat([seq, padding]))
            return torch.stack(padded)

        return {
            CHOSEN_INPUT_IDS_KEY: pad_to_length(chosen_ids, max_len),
            REJECTED_INPUT_IDS_KEY: pad_to_length(rejected_ids, max_len),
        }
