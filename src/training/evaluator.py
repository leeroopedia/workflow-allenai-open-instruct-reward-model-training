"""
Reward model evaluation.

Evaluates a trained reward model on preference data, computing accuracy
(how often the model ranks chosen > rejected), loss, and reward distributions.
"""

import logging
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.data.collator import CHOSEN_INPUT_IDS_KEY, REJECTED_INPUT_IDS_KEY
from src.models.reward_model import get_reward

logger = logging.getLogger(__name__)


def evaluate(
    model: PreTrainedModel,
    dataloader: DataLoader,
    tokenizer: PreTrainedTokenizer,
    max_sampled_texts: int = 0,
) -> tuple[dict, dict | None]:
    """Evaluate a reward model on preference data.

    Computes pairwise accuracy (chosen reward > rejected reward), loss,
    and reward statistics. Optionally samples decoded texts for inspection.

    Args:
        model: The reward model to evaluate.
        dataloader: DataLoader with preference pairs.
        tokenizer: Tokenizer for decoding (used when sampling texts).
        max_sampled_texts: Number of examples to decode for inspection.
            Set to 0 to skip text sampling.

    Returns:
        Tuple of (metrics_dict, sample_table):
            - metrics_dict: Evaluation metrics including accuracy, loss,
              and reward statistics.
            - sample_table: Dictionary of sampled texts and predictions,
              or None if max_sampled_texts is 0.
    """
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    total_chosen_rewards = 0.0
    total_rejected_rewards = 0.0
    total_reward_margin = 0.0
    total_batches = 0

    table = None
    if max_sampled_texts > 0:
        table = defaultdict(list)

    with torch.no_grad():
        for data in tqdm(dataloader, desc="Evaluating"):
            query_responses = torch.cat(
                (data[CHOSEN_INPUT_IDS_KEY], data[REJECTED_INPUT_IDS_KEY]),
                dim=0,
            )
            _, predicted_reward, _ = get_reward(
                model, query_responses, tokenizer.pad_token_id, 0
            )
            chosen_rewards = predicted_reward[: data[CHOSEN_INPUT_IDS_KEY].shape[0]]
            rejected_rewards = predicted_reward[data[CHOSEN_INPUT_IDS_KEY].shape[0] :]

            accuracy = (chosen_rewards > rejected_rewards).float().mean()
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

            total_loss += loss.item()
            total_accuracy += accuracy.item()
            total_chosen_rewards += chosen_rewards.mean().item()
            total_rejected_rewards += rejected_rewards.mean().item()
            total_reward_margin += (chosen_rewards - rejected_rewards).mean().item()
            total_batches += 1

            # Sample texts for inspection
            if table is not None and len(table["chosen_reward"]) < max_sampled_texts:
                chosen_texts = tokenizer.batch_decode(
                    data[CHOSEN_INPUT_IDS_KEY], skip_special_tokens=True
                )
                rejected_texts = tokenizer.batch_decode(
                    data[REJECTED_INPUT_IDS_KEY], skip_special_tokens=True
                )

                for c_text, r_text, c_rew, r_rew in zip(
                    chosen_texts, rejected_texts, chosen_rewards, rejected_rewards
                ):
                    if len(table["chosen_reward"]) >= max_sampled_texts:
                        break
                    table["chosen_text"].append(c_text[:200])
                    table["rejected_text"].append(r_text[:200])
                    table["chosen_reward"].append(round(c_rew.item(), 4))
                    table["rejected_reward"].append(round(r_rew.item(), 4))
                    table["correct"].append(bool(c_rew > r_rew))

    model.train()

    if total_batches == 0:
        logger.warning("No evaluation batches processed")
        return {}, table

    metrics = {
        "eval/rm/accuracy": total_accuracy / total_batches,
        "eval/rm/loss": total_loss / total_batches,
        "eval/rm/chosen_rewards": total_chosen_rewards / total_batches,
        "eval/rm/rejected_rewards": total_rejected_rewards / total_batches,
        "eval/rm/reward_margin": total_reward_margin / total_batches,
    }

    return metrics, table
