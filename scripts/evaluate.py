#!/usr/bin/env python3
"""
Evaluate a trained reward model on preference data.

Loads a trained reward model and evaluates it on a preference dataset,
reporting accuracy, loss, and reward statistics.

Usage:
    python scripts/evaluate.py \
        --model_name_or_path output/reward_model__8__1234567890 \
        --dataset_name allenai/llama-3.1-tulu-3-8b-preference-mixture \
        --split test

    python scripts/evaluate.py --help
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.collator import PreferenceCollator
from src.data.dataset import load_preference_dataset
from src.models.reward_model import disable_dropout
from src.training.evaluator import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name_or_path", type=str, required=True,
        help="Path to the trained reward model",
    )
    parser.add_argument(
        "--dataset_name", type=str, required=True,
        help="HuggingFace dataset name or path",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate on")
    parser.add_argument("--batch_size", type=int, default=4, help="Evaluation batch size")
    parser.add_argument("--max_token_length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--max_prompt_token_length", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=10, help="Number of sample texts to display")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info(f"Loading model from {args.model_name_or_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path, num_labels=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    disable_dropout(model)
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    logger.info(f"Loading dataset: {args.dataset_name} (split={args.split})")
    dataset = load_preference_dataset(
        dataset_mixer_list=[args.dataset_name, "1.0"],
        tokenizer=tokenizer,
        max_token_length=args.max_token_length,
        max_prompt_token_length=args.max_prompt_token_length,
        split=args.split,
    )

    collator = PreferenceCollator(pad_token_id=tokenizer.pad_token_id)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collator)

    logger.info("Running evaluation...")
    metrics, table = evaluate(model, dataloader, tokenizer, max_sampled_texts=args.max_samples)

    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    logger.info("=" * 50)
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.4f}")

    if table:
        logger.info(f"\nSample predictions ({len(table['chosen_reward'])} examples):")
        for i in range(len(table["chosen_reward"])):
            logger.info(f"  [{i+1}] chosen={table['chosen_reward'][i]:.4f}, "
                        f"rejected={table['rejected_reward'][i]:.4f}, "
                        f"correct={table['correct'][i]}")

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
