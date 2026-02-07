"""
Reward model loading, initialization, and scoring.

The reward model is a sequence classification model (num_labels=1) built on top
of a pre-trained language model. It outputs a scalar reward score for each input
sequence, representing the quality of the response.

Key design choices from the Open Instruct implementation:
- Dropout is disabled for training stability (see https://arxiv.org/pdf/1909.08593)
- The score head is initialized with std = 1/sqrt(hidden_size + 1)
  (see https://arxiv.org/abs/2009.01325, p. 11)
"""

import logging

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def layer_init(layer: nn.Module, std: float) -> nn.Module:
    """Initialize a layer's weights with normal distribution.

    Args:
        layer: The neural network layer to initialize.
        std: Standard deviation for the normal distribution.

    Returns:
        The initialized layer.
    """
    torch.nn.init.normal_(layer.weight, std=std)
    return layer


def disable_dropout(model: nn.Module) -> None:
    """Disable all dropout layers in a model.

    This follows the PPO training convention where dropout is disabled
    for reward model training stability.

    Args:
        model: The model in which to disable dropout.
    """
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0


def load_reward_model(
    model_name_or_path: str,
    model_revision: str = "main",
    gradient_checkpointing: bool = True,
    tokenizer: PreTrainedTokenizer | None = None,
) -> PreTrainedModel:
    """Load and initialize a reward model from a pre-trained checkpoint.

    Loads an AutoModelForSequenceClassification with a single output label
    (scalar reward), disables dropout, resizes embeddings if needed, and
    initializes the score head.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        model_revision: Model revision/branch to load.
        gradient_checkpointing: Whether to enable gradient checkpointing
            for memory efficiency.
        tokenizer: Optional tokenizer for embedding resizing.

    Returns:
        Initialized reward model ready for training.
    """
    logger.info(f"Loading reward model from: {model_name_or_path} (revision: {model_revision})")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        revision=model_revision,
        num_labels=1,
    )

    # Resize embeddings if tokenizer has more tokens than the model
    if tokenizer is not None:
        embedding_size = model.get_input_embeddings().weight.shape[0]
        if len(tokenizer) > embedding_size:
            logger.info(f"Resizing embeddings from {embedding_size} to {len(tokenizer)}")
            model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)

    # Enable gradient checkpointing for memory efficiency
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    # Disable dropout for training stability
    disable_dropout(model)

    # Initialize the score head with calibrated standard deviation
    hidden_size = model.config.hidden_size
    init_std = 1.0 / np.sqrt(hidden_size + 1)
    layer_init(model.score, std=init_std)
    logger.info(f"Score head initialized with std={init_std:.6f} (hidden_size={hidden_size})")

    return model


def first_true_indices(bools: torch.Tensor) -> torch.Tensor:
    """Find the index of the first True value in each row.

    Args:
        bools: Boolean tensor of shape (batch_size, seq_len).

    Returns:
        Tensor of shape (batch_size,) with the index of the first True
        value in each row, or seq_len if no True value exists.
    """
    seq_len = bools.shape[1]
    # Use argmax on the boolean tensor; if no True exists, argmax returns 0
    # but we want seq_len in that case
    indices = torch.arange(seq_len, device=bools.device).unsqueeze(0)
    # Set non-True positions to seq_len
    indices = torch.where(bools, indices, torch.tensor(seq_len, device=bools.device))
    return indices.min(dim=1).values


def get_reward(
    model: nn.Module,
    query_responses: torch.Tensor,
    pad_token_id: int,
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute reward scores for a batch of sequences.

    Runs the reward model forward pass and extracts the scalar reward
    at the last non-padding token position for each sequence.

    Args:
        model: The reward model (AutoModelForSequenceClassification).
        query_responses: Token IDs of shape (batch_size, seq_len).
        pad_token_id: The padding token ID.
        context_length: Length of the prompt/context prefix.

    Returns:
        Tuple of (reward_logits, final_scores, sequence_lengths):
            - reward_logits: Per-token scores, shape (batch_size, seq_len).
            - final_scores: Scalar reward per sequence, shape (batch_size,).
            - sequence_lengths: Length of each sequence, shape (batch_size,).
    """
    attention_mask = query_responses != pad_token_id
    position_ids = attention_mask.cumsum(1) - attention_mask.long()

    lm_backbone = getattr(model, model.base_model_prefix)
    input_ids = torch.masked_fill(query_responses, ~attention_mask, 0)

    output = lm_backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        return_dict=True,
        output_hidden_states=True,
        use_cache=False,
    )

    reward_logits = model.score(output.hidden_states[-1])

    # Find the position of the last non-padding token
    sequence_lengths = first_true_indices(query_responses[:, context_length:] == pad_token_id) - 1 + context_length

    final_scores = reward_logits[
        torch.arange(reward_logits.size(0), device=reward_logits.device),
        sequence_lengths,
    ].squeeze(-1)

    return reward_logits, final_scores, sequence_lengths
