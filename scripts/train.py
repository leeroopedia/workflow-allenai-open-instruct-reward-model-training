#!/usr/bin/env python3
"""
Train a reward model on preference data.

This is the main entry point for reward model training. It loads a
pre-trained language model, attaches a scalar value head, and trains
it to score chosen responses higher than rejected ones using the
Bradley-Terry pairwise ranking loss.

Usage:
    # Train with default config
    python scripts/train.py --config config/default.yaml

    # Train with overrides
    python scripts/train.py --config config/default.yaml \
        --model_name_or_path meta-llama/Llama-3.1-8B \
        --learning_rate 3e-6

    # Distributed training with Accelerate + DeepSpeed
    accelerate launch --mixed_precision bf16 --use_deepspeed \
        --deepspeed_config_file config/deepspeed_zero3.json \
        scripts/train.py --config config/default.yaml
"""

import argparse
import logging
import os
import random
import sys

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.collator import PreferenceCollator
from src.data.dataset import load_preference_dataset
from src.models.reward_model import load_reward_model
from src.training.trainer import RewardModelTrainer, TrainingConfig
from src.utils.checkpoint import push_to_hub
from src.utils.config import load_config, merge_config_with_args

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

    # Config file
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )

    # Model overrides
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None)

    # Tokenizer overrides
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--tokenizer_revision", type=str, default=None)
    parser.add_argument("--use_slow_tokenizer", action="store_true", default=None)

    # Dataset overrides
    parser.add_argument("--dataset_mixer_list", nargs="+", type=str, default=None)
    parser.add_argument("--dataset_mixer_eval_list", nargs="+", type=str, default=None)
    parser.add_argument("--max_token_length", type=int, default=None)
    parser.add_argument("--max_prompt_token_length", type=int, default=None)

    # Training overrides
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_train_epochs", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lr_scheduler_type", type=str, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_evals", type=int, default=None)

    # Output overrides
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--push_to_hub", action="store_true", default=None)
    parser.add_argument("--hf_repo_id", type=str, default=None)
    parser.add_argument("--hf_repo_revision", type=str, default=None)

    # Tracking overrides
    parser.add_argument("--with_tracking", action="store_true", default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--exp_name", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Extract config sections with CLI overrides
    model_cfg = config.get("model", {})
    tokenizer_cfg = config.get("tokenizer", {})
    dataset_cfg = config.get("dataset", {})
    training_cfg = config.get("training", {})
    output_cfg = config.get("output", {})
    tracking_cfg = config.get("tracking", {})

    # Apply CLI overrides
    model_name = args.model_name_or_path or model_cfg.get("model_name_or_path", "meta-llama/Llama-3.1-8B")
    model_revision = args.model_revision or model_cfg.get("model_revision", "main")
    gradient_checkpointing = (
        args.gradient_checkpointing
        if args.gradient_checkpointing is not None
        else model_cfg.get("gradient_checkpointing", True)
    )

    tokenizer_name = args.tokenizer_name or tokenizer_cfg.get("tokenizer_name_or_path") or model_name
    seed = args.seed if args.seed is not None else training_cfg.get("seed", 42)
    max_token_length = args.max_token_length or dataset_cfg.get("max_token_length", 4096)
    max_prompt_token_length = args.max_prompt_token_length or dataset_cfg.get("max_prompt_token_length", 2048)

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    logger.info("=" * 60)
    logger.info("Reward Model Training")
    logger.info("=" * 60)
    logger.info(f"Model: {model_name}")
    logger.info(f"Tokenizer: {tokenizer_name}")

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        revision=args.tokenizer_revision or tokenizer_cfg.get("tokenizer_revision") or model_revision,
        use_fast=not (args.use_slow_tokenizer or tokenizer_cfg.get("use_slow_tokenizer", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load datasets
    dataset_mixer_list = args.dataset_mixer_list or dataset_cfg.get("train_mixer_list", [])
    if not dataset_mixer_list:
        raise ValueError("No training dataset specified. Use --dataset_mixer_list or set in config.")

    logger.info(f"Loading training dataset: {dataset_mixer_list}")
    train_dataset = load_preference_dataset(
        dataset_mixer_list=dataset_mixer_list,
        tokenizer=tokenizer,
        max_token_length=max_token_length,
        max_prompt_token_length=max_prompt_token_length,
        split="train",
        seed=seed,
    )

    eval_dataset = None
    eval_mixer_list = args.dataset_mixer_eval_list or dataset_cfg.get("eval_mixer_list", [])
    if eval_mixer_list:
        logger.info(f"Loading eval dataset: {eval_mixer_list}")
        eval_dataset = load_preference_dataset(
            dataset_mixer_list=eval_mixer_list,
            tokenizer=tokenizer,
            max_token_length=max_token_length,
            max_prompt_token_length=max_prompt_token_length,
            split="test",
            seed=seed,
        )

    # Create data collator and loaders
    collator = PreferenceCollator(pad_token_id=tokenizer.pad_token_id)
    batch_size = args.per_device_train_batch_size or training_cfg.get("per_device_train_batch_size", 4)
    eval_batch_size = args.per_device_eval_batch_size or training_cfg.get("per_device_eval_batch_size", 4)

    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator,
    )

    eval_dataloader = None
    if eval_dataset is not None:
        eval_dataloader = DataLoader(
            eval_dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collator,
        )

    # Load model
    model = load_reward_model(
        model_name_or_path=model_name,
        model_revision=model_revision,
        gradient_checkpointing=gradient_checkpointing,
        tokenizer=tokenizer,
    )

    # Configure training
    training_config = TrainingConfig(
        learning_rate=args.learning_rate or training_cfg.get("learning_rate", 3e-6),
        num_train_epochs=args.num_train_epochs if args.num_train_epochs is not None else training_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps or training_cfg.get("gradient_accumulation_steps", 4),
        lr_scheduler_type=args.lr_scheduler_type or training_cfg.get("lr_scheduler_type", "linear"),
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else training_cfg.get("warmup_steps", 0),
        seed=seed,
        num_evals=args.num_evals if args.num_evals is not None else training_cfg.get("num_evals", 3),
        output_dir=args.output_dir or output_cfg.get("output_dir", "output"),
        exp_name=args.exp_name or tracking_cfg.get("exp_name", "reward_model"),
        with_tracking=args.with_tracking if args.with_tracking else tracking_cfg.get("with_tracking", False),
        wandb_project=args.wandb_project or tracking_cfg.get("wandb_project", "reward_model_training"),
        wandb_entity=args.wandb_entity or tracking_cfg.get("wandb_entity"),
    )

    # Train
    trainer = RewardModelTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        config=training_config,
    )

    final_metrics = trainer.train()
    logger.info(f"Final metrics: {final_metrics}")

    # Save
    output_path = trainer.save()
    logger.info(f"Model saved to: {output_path}")

    # Optionally push to hub
    do_push = args.push_to_hub if args.push_to_hub else output_cfg.get("push_to_hub", False)
    if do_push:
        hf_repo_id = args.hf_repo_id or output_cfg.get("hf_repo_id")
        hf_repo_revision = args.hf_repo_revision or output_cfg.get("hf_repo_revision")
        if hf_repo_id:
            push_to_hub(output_path, hf_repo_id, hf_repo_revision)
        else:
            logger.warning("push_to_hub enabled but no hf_repo_id specified")

    logger.info("Reward model training completed successfully!")


if __name__ == "__main__":
    main()
