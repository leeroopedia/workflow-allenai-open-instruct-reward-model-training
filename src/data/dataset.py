"""
Preference dataset loading and preprocessing.

Loads HuggingFace datasets containing chosen/rejected response pairs,
tokenizes them, and prepares them for reward model training.
"""

import logging
from typing import Optional

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

CHOSEN_KEY = "chosen"
REJECTED_KEY = "rejected"
CHOSEN_INPUT_IDS_KEY = "chosen_input_ids"
REJECTED_INPUT_IDS_KEY = "rejected_input_ids"


def tokenize_preference_pair(
    example: dict,
    tokenizer: PreTrainedTokenizer,
    max_token_length: int,
    max_prompt_token_length: int,
) -> dict:
    """Tokenize a single chosen/rejected preference pair.

    Applies the tokenizer's chat template to both the chosen and rejected
    messages, then tokenizes and truncates to the configured lengths.

    Args:
        example: A dataset row with 'chosen' and 'rejected' message lists.
        tokenizer: The tokenizer to use.
        max_token_length: Maximum total sequence length.
        max_prompt_token_length: Maximum prompt-only length.

    Returns:
        Dictionary with 'chosen_input_ids' and 'rejected_input_ids'.
    """
    chosen_messages = example[CHOSEN_KEY]
    rejected_messages = example[REJECTED_KEY]

    chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False)
    rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False)

    chosen_ids = tokenizer(
        chosen_text,
        truncation=True,
        max_length=max_token_length,
        add_special_tokens=False,
    )["input_ids"]

    rejected_ids = tokenizer(
        rejected_text,
        truncation=True,
        max_length=max_token_length,
        add_special_tokens=False,
    )["input_ids"]

    return {
        CHOSEN_INPUT_IDS_KEY: chosen_ids,
        REJECTED_INPUT_IDS_KEY: rejected_ids,
    }


def filter_by_length(
    example: dict,
    max_token_length: int,
    max_prompt_token_length: int,
) -> bool:
    """Filter examples exceeding token length limits.

    Args:
        example: A tokenized dataset row.
        max_token_length: Maximum total sequence length.
        max_prompt_token_length: Maximum prompt-only length (unused in basic filter).

    Returns:
        True if the example should be kept.
    """
    chosen_len = len(example[CHOSEN_INPUT_IDS_KEY])
    rejected_len = len(example[REJECTED_INPUT_IDS_KEY])
    return chosen_len <= max_token_length and rejected_len <= max_token_length


def load_preference_dataset(
    dataset_mixer_list: list[str],
    tokenizer: PreTrainedTokenizer,
    max_token_length: int = 4096,
    max_prompt_token_length: int = 2048,
    split: str = "train",
    seed: int = 42,
    num_proc: int = 4,
    dataset_split: Optional[str] = None,
) -> Dataset:
    """Load and preprocess a preference dataset for reward model training.

    Loads one or more HuggingFace datasets specified in a mixer list format
    (alternating dataset names and weights), tokenizes the chosen/rejected
    pairs, filters by length, and shuffles.

    Args:
        dataset_mixer_list: Alternating list of dataset names and weights,
            e.g. ["dataset_name", "1.0", "dataset2", "0.5"].
        tokenizer: The tokenizer to use for encoding.
        max_token_length: Maximum total sequence length.
        max_prompt_token_length: Maximum prompt-only length.
        split: Which dataset split to load.
        seed: Random seed for shuffling.
        num_proc: Number of processes for parallel tokenization.
        dataset_split: Override split name if different from 'split'.

    Returns:
        A preprocessed and shuffled HuggingFace Dataset.
    """
    # Parse mixer list: alternating [name, weight, name, weight, ...]
    datasets_list = []
    i = 0
    while i < len(dataset_mixer_list):
        name = dataset_mixer_list[i]
        weight = float(dataset_mixer_list[i + 1]) if i + 1 < len(dataset_mixer_list) else 1.0
        actual_split = dataset_split if dataset_split else split
        logger.info(f"Loading dataset: {name} (weight={weight}, split={actual_split})")
        ds = load_dataset(name, split=actual_split)
        datasets_list.append((ds, weight))
        i += 2

    # For simplicity, concatenate with the first dataset
    # (full mixer logic with weighted sampling is in the original Open Instruct)
    if len(datasets_list) == 0:
        raise ValueError("No datasets specified in dataset_mixer_list")

    combined = datasets_list[0][0]
    for ds, _ in datasets_list[1:]:
        from datasets import concatenate_datasets
        combined = concatenate_datasets([combined, ds])

    logger.info(f"Combined dataset size: {len(combined)} examples")

    # Tokenize
    combined = combined.map(
        lambda ex: tokenize_preference_pair(ex, tokenizer, max_token_length, max_prompt_token_length),
        num_proc=num_proc,
        desc="Tokenizing preference pairs",
    )

    # Filter by length
    original_size = len(combined)
    combined = combined.filter(
        lambda ex: filter_by_length(ex, max_token_length, max_prompt_token_length),
        num_proc=num_proc,
        desc="Filtering by length",
    )
    logger.info(f"Filtered {original_size - len(combined)} examples exceeding max length")

    # Keep only the tokenized columns
    combined = combined.select_columns([CHOSEN_INPUT_IDS_KEY, REJECTED_INPUT_IDS_KEY])

    # Shuffle
    combined = combined.shuffle(seed=seed)
    logger.info(f"Final dataset size: {len(combined)} examples")

    return combined
