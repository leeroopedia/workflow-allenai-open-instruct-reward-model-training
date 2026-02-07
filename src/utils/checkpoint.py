"""
Model checkpoint saving and HuggingFace Hub upload.

Handles saving models trained with Accelerate/DeepSpeed, including
proper state dict gathering across distributed processes.
"""

import logging

import torch
import transformers
from accelerate import Accelerator
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)


def save_with_accelerate(
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizer,
    output_dir: str,
    use_lora: bool = False,
) -> None:
    """Save a model and tokenizer using Accelerate's distributed saving.

    Properly gathers model state from all DeepSpeed processes before saving.
    Only the main process writes files to disk.

    Args:
        accelerator: The Accelerate accelerator instance.
        model: The model to save (may be wrapped by DeepSpeed).
        tokenizer: The tokenizer to save alongside the model.
        output_dir: Directory to save the model files.
        use_lora: Whether the model uses LoRA adapters.
    """
    logger.info(f"Saving model to {output_dir}")

    model.generation_config = transformers.GenerationConfig(
        temperature=None,
        top_p=None,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    unwrapped_model = accelerator.unwrap_model(model)
    state_dict = accelerator.get_state_dict(model)

    if use_lora:
        if accelerator.is_main_process:
            unwrapped_model.save_pretrained(output_dir, state_dict=state_dict)
    else:
        unwrapped_model.save_pretrained(
            output_dir,
            is_main_process=accelerator.is_main_process,
            save_function=accelerator.save,
            state_dict=state_dict,
            safe_serialization=False,
        )

    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Model and tokenizer saved to {output_dir}")


def push_to_hub(
    output_dir: str,
    hf_repo_id: str,
    hf_repo_revision: str | None = None,
    private: bool = True,
) -> None:
    """Push a saved model directory to HuggingFace Hub.

    Creates the repository if it doesn't exist, optionally creates a
    branch, and uploads all files from the output directory.

    Args:
        output_dir: Local directory containing the model files.
        hf_repo_id: HuggingFace repository ID (e.g. "user/model-name").
        hf_repo_revision: Optional branch name to push to.
        private: Whether the repository should be private.
    """
    api = HfApi()

    if not api.repo_exists(hf_repo_id):
        api.create_repo(hf_repo_id, exist_ok=True, private=private)
        logger.info(f"Created repository: {hf_repo_id}")

    if hf_repo_revision is not None:
        api.create_branch(repo_id=hf_repo_id, branch=hf_repo_revision, exist_ok=True)

    api.upload_folder(
        repo_id=hf_repo_id,
        revision=hf_repo_revision,
        folder_path=output_dir,
        commit_message="Upload reward model checkpoint",
        run_as_future=False,
    )
    logger.info(f"Pushed to https://huggingface.co/{hf_repo_id}/tree/{hf_repo_revision or 'main'}")
