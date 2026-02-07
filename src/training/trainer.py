"""
Reward model training loop.

Implements the Bradley-Terry pairwise ranking loss training loop using
Accelerate and DeepSpeed for distributed training. The loss function is:

    L = -log(sigmoid(r_chosen - r_rejected))

where r_chosen and r_rejected are the scalar rewards assigned by the model
to the chosen and rejected responses respectively.
"""

import logging
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizer, get_scheduler

from src.data.collator import CHOSEN_INPUT_IDS_KEY, REJECTED_INPUT_IDS_KEY
from src.models.reward_model import get_reward

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for the reward model training loop.

    Attributes:
        learning_rate: Peak learning rate for AdamW.
        num_train_epochs: Number of passes over the training data.
        per_device_train_batch_size: Batch size per GPU.
        gradient_accumulation_steps: Number of steps to accumulate before update.
        lr_scheduler_type: Learning rate schedule type.
        warmup_steps: Number of warmup steps for the scheduler.
        seed: Random seed for reproducibility.
        num_evals: Number of evaluation runs during training.
        output_dir: Directory for saving checkpoints.
        exp_name: Experiment name for logging.
        with_tracking: Whether to use W&B tracking.
        wandb_project: W&B project name.
        wandb_entity: W&B entity.
        eps: Adam epsilon.
    """
    learning_rate: float = 3e-6
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    lr_scheduler_type: str = "linear"
    warmup_steps: int = 0
    seed: int = 8
    num_evals: int = 3
    output_dir: str = "output"
    exp_name: str = "reward_model"
    with_tracking: bool = False
    wandb_project: str = "reward_model_training"
    wandb_entity: str | None = None
    eps: float = 1e-5


class RewardModelTrainer:
    """Trains a reward model on preference data using pairwise ranking loss.

    Handles the full training lifecycle: optimizer setup, distributed training
    with Accelerate/DeepSpeed, metric logging, periodic evaluation, and
    checkpoint saving.

    Args:
        model: The reward model to train.
        tokenizer: Tokenizer for the model.
        train_dataloader: DataLoader for training data.
        eval_dataloader: Optional DataLoader for evaluation data.
        config: Training hyperparameters.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        train_dataloader: DataLoader,
        eval_dataloader: DataLoader | None = None,
        config: TrainingConfig | None = None,
    ):
        self.config = config or TrainingConfig()
        self.tokenizer = tokenizer
        self.eval_dataloader = eval_dataloader

        # Setup accelerator
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
        )
        self.device = self.accelerator.device

        # Compute batch sizes
        self.world_size = self.accelerator.num_processes
        self.micro_batch_size = self.config.per_device_train_batch_size * self.world_size
        self.batch_size = (
            self.config.per_device_train_batch_size
            * self.world_size
            * self.config.gradient_accumulation_steps
        )

        # Setup optimizer and scheduler
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            eps=self.config.eps,
        )

        total_episodes = self.config.num_train_epochs * len(train_dataloader.dataset)
        self.num_training_steps = total_episodes // self.batch_size
        self.eval_freq = max(1, total_episodes // self.micro_batch_size // max(1, self.config.num_evals))

        scheduler = get_scheduler(
            self.config.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=self.num_training_steps * self.config.num_train_epochs,
        )

        # Prepare with accelerator
        self.model, self.optimizer, self.train_dataloader = self.accelerator.prepare(
            model, optimizer, train_dataloader
        )
        self.scheduler = scheduler

        if self.eval_dataloader is not None:
            self.eval_dataloader = self.accelerator.prepare(self.eval_dataloader)

        # Setup run name and output directory
        run_name = f"{self.config.exp_name}__{self.config.seed}__{int(time.time())}"
        self.output_dir = os.path.join(self.config.output_dir, run_name)

        # Setup tracking
        if self.config.with_tracking and self.accelerator.is_main_process:
            import wandb
            wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                config={
                    "learning_rate": self.config.learning_rate,
                    "epochs": self.config.num_train_epochs,
                    "batch_size": self.batch_size,
                    "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                },
                name=run_name,
            )

    def train(self) -> dict:
        """Run the training loop.

        Returns:
            Dictionary with final training metrics.
        """
        grad_accum = self.config.gradient_accumulation_steps

        # Metric accumulators
        losses = torch.zeros((grad_accum,), device=self.device)
        accuracies = torch.zeros((grad_accum,), device=self.device)
        chosen_rewards_acc = torch.zeros((grad_accum,), device=self.device)
        rejected_rewards_acc = torch.zeros((grad_accum,), device=self.device)
        reward_margin_acc = torch.zeros((grad_accum,), device=self.device)
        local_metrics = torch.zeros((5,), device=self.device)

        training_step = 0
        grad_idx = 0
        episode = 0

        self.model.train()
        logger.info(f"Starting training for {self.config.num_train_epochs} epoch(s)")
        logger.info(f"  Batch size per device: {self.config.per_device_train_batch_size}")
        logger.info(f"  Gradient accumulation steps: {grad_accum}")
        logger.info(f"  Total optimization steps: {self.num_training_steps}")

        for epoch in range(self.config.num_train_epochs):
            logger.info(f"--- Epoch {epoch + 1}/{self.config.num_train_epochs} ---")

            for data in self.train_dataloader:
                episode += self.micro_batch_size
                training_step += 1

                # Concatenate chosen and rejected for a single forward pass
                query_responses = torch.cat(
                    (data[CHOSEN_INPUT_IDS_KEY], data[REJECTED_INPUT_IDS_KEY]),
                    dim=0,
                )

                with self.accelerator.accumulate(self.model):
                    _, predicted_reward, _ = get_reward(
                        self.model,
                        query_responses,
                        self.tokenizer.pad_token_id,
                        0,
                    )
                    chosen_reward = predicted_reward[: data[CHOSEN_INPUT_IDS_KEY].shape[0]]
                    rejected_reward = predicted_reward[data[CHOSEN_INPUT_IDS_KEY].shape[0] :]

                    accuracy = (chosen_reward > rejected_reward).float().mean()
                    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()

                    self.accelerator.backward(loss)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                # Track metrics
                with torch.no_grad():
                    losses[grad_idx] = loss
                    accuracies[grad_idx] = accuracy
                    chosen_rewards_acc[grad_idx] = chosen_reward.mean()
                    rejected_rewards_acc[grad_idx] = rejected_reward.mean()
                    reward_margin_acc[grad_idx] = (chosen_reward - rejected_reward).mean()
                    grad_idx = (grad_idx + 1) % grad_accum

                    if training_step % grad_accum == 0:
                        self.scheduler.step()

                        local_metrics[0] = accuracies.mean()
                        local_metrics[1] = losses.mean()
                        local_metrics[2] = chosen_rewards_acc.mean()
                        local_metrics[3] = rejected_rewards_acc.mean()
                        local_metrics[4] = reward_margin_acc.mean()

                        global_metrics = self.accelerator.reduce(local_metrics, reduction="mean").tolist()

                        metrics = {
                            "episode": episode,
                            "train/rm/accuracy": global_metrics[0],
                            "train/rm/loss": global_metrics[1],
                            "train/rm/chosen_rewards": global_metrics[2],
                            "train/rm/rejected_rewards": global_metrics[3],
                            "train/rm/reward_margin": global_metrics[4],
                            "train/rm/lr": self.scheduler.get_last_lr()[0],
                        }

                        if self.accelerator.is_main_process:
                            logger.info(
                                f"Step {training_step // grad_accum}: "
                                f"loss={metrics['train/rm/loss']:.4f}, "
                                f"acc={metrics['train/rm/accuracy']:.4f}, "
                                f"margin={metrics['train/rm/reward_margin']:.4f}"
                            )

                            if self.config.with_tracking:
                                import wandb
                                wandb.log(metrics)

                # Periodic evaluation
                if (
                    self.config.num_evals > 0
                    and training_step > 1
                    and training_step % self.eval_freq == 0
                    and self.eval_dataloader is not None
                ):
                    from src.training.evaluator import evaluate
                    eval_metrics, _ = evaluate(
                        self.model, self.eval_dataloader, self.tokenizer
                    )
                    if self.accelerator.is_main_process:
                        logger.info(f"Eval: {eval_metrics}")
                        if self.config.with_tracking:
                            import wandb
                            wandb.log(eval_metrics)

        logger.info("Training complete")
        return {
            "final_loss": metrics.get("train/rm/loss", 0.0),
            "final_accuracy": metrics.get("train/rm/accuracy", 0.0),
        }

    def save(self, chat_template_name: str = "tulu") -> str:
        """Save the trained model and tokenizer.

        Args:
            chat_template_name: Name of the chat template for generation config.

        Returns:
            Path to the saved model directory.
        """
        from src.utils.checkpoint import save_with_accelerate

        os.makedirs(self.output_dir, exist_ok=True)
        save_with_accelerate(
            self.accelerator,
            self.model,
            self.tokenizer,
            self.output_dir,
        )
        logger.info(f"Model saved to {self.output_dir}")
        return self.output_dir
