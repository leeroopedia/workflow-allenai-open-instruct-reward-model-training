# Reward Model Training

> Train a reward model to score language model responses by quality, enabling preference-based reinforcement learning for LLM post-training.

## Overview

### What is this?

A reward model learns to predict which of two responses a human would prefer. Given a prompt and two responses (one "chosen" and one "rejected"), the model learns to assign a higher scalar score to the preferred response. This score can then be used to guide reinforcement learning (PPO, GRPO) or to rank and filter model outputs.

### Why use this?

Training a reward model is a key step in RLHF (Reinforcement Learning from Human Feedback) pipelines. Without a reward model, you would need human evaluators to judge every model output during RL training, which is impractical. The reward model acts as an automated proxy for human preferences, enabling scalable preference optimization.

### When to use this?

Use this workflow when you:

- Have preference data (chosen/rejected response pairs) and want to train a reward signal
- Are building an RLHF pipeline and need a reward model for PPO or similar algorithms
- Want to score and rank model outputs for best-of-n sampling
- Are reproducing the Tulu 3 post-training pipeline

**Example use cases:**

- Training a reward model from an SFT checkpoint to use in PPO-based fine-tuning
- Building a scoring function for filtering synthetic data by quality
- Evaluating how well a model's outputs align with human preferences

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (1+ GPUs; 16 GPUs recommended for 8B models)
- ~40 GB GPU memory per device for 8B parameter models with gradient checkpointing

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-allenai-open-instruct-reward-model-training.git
cd workflow-allenai-open-instruct-reward-model-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single GPU training with default config
python scripts/train.py --config config/default.yaml

# Override model and dataset
python scripts/train.py --config config/default.yaml \
    --model_name_or_path meta-llama/Llama-3.1-8B \
    --dataset_mixer_list allenai/llama-3.1-tulu-3-8b-preference-mixture 1.0 \
    --learning_rate 3e-6

# Distributed training with DeepSpeed ZeRO Stage 3
accelerate launch --mixed_precision bf16 --num_processes 8 \
    --use_deepspeed --deepspeed_config_file config/deepspeed_zero3.json \
    scripts/train.py --config config/default.yaml
```

---

## Project Structure

```
workflow-allenai-open-instruct-reward-model-training/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml              # Default training hyperparameters
│   └── deepspeed_zero3.json      # DeepSpeed ZeRO Stage 3 config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # Preference dataset loading & tokenization
│   │   └── collator.py           # Batch collation with padding
│   ├── models/
│   │   ├── __init__.py
│   │   └── reward_model.py       # Model loading, scoring, initialization
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Training loop with Bradley-Terry loss
│   │   └── evaluator.py          # Evaluation metrics (accuracy, loss, margin)
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── checkpoint.py         # Model saving & HuggingFace Hub upload
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── evaluate.py               # Standalone evaluation script
│   └── launch_distributed.sh     # Convenience script for distributed launch
└── tests/
    ├── __init__.py
    ├── test_collator.py          # Data collator tests
    └── test_reward_model.py      # Reward model utility tests
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data loading, model definition, training logic, and utilities. The `scripts/` directory provides clear entry points, while `config/` separates hyperparameters from code, making it easy to experiment with different settings without modifying source files.

---

## Configuration

Training is configured via YAML files in `config/`. All parameters can be overridden from the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_name_or_path` | Base model checkpoint (typically an SFT model) | `allenai/Llama-3.1-Tulu-3-8B-SFT` |
| `model.gradient_checkpointing` | Trade compute for memory savings | `true` |
| `dataset.train_mixer_list` | Training dataset(s) with weights | `["allenai/llama-3.1-tulu-3-8b-preference-mixture", "1.0"]` |
| `dataset.max_token_length` | Maximum total sequence length | `4096` |
| `training.learning_rate` | Peak learning rate | `3e-6` |
| `training.num_train_epochs` | Number of training epochs | `1` |
| `training.per_device_train_batch_size` | Batch size per GPU | `4` |
| `training.gradient_accumulation_steps` | Gradient accumulation steps | `4` |
| `training.lr_scheduler_type` | Learning rate schedule | `linear` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Data

The training data must be a HuggingFace dataset with `chosen` and `rejected` columns, each containing a list of chat messages:

```json
{
  "chosen": [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "2+2 equals 4."}
  ],
  "rejected": [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "The answer is 5."}
  ]
}
```

#### 2. Configure Training

Edit `config/default.yaml` or create a new config file. The Tulu 3 recipe uses:

- **Model**: An SFT checkpoint as the starting point
- **Data**: A curated preference mixture
- **Training**: 1 epoch, linear LR decay, batch size 128 (4 per device x 4 accumulation x 8 GPUs)

#### 3. Launch Training

For single GPU (development/debugging):
```bash
python scripts/train.py --config config/default.yaml
```

For multi-GPU with DeepSpeed:
```bash
bash scripts/launch_distributed.sh
```

Or with custom settings:
```bash
NUM_PROCESSES=16 CONFIG=config/default.yaml bash scripts/launch_distributed.sh \
    --learning_rate 1e-6 --num_train_epochs 2
```

#### 4. Evaluate

```bash
python scripts/evaluate.py \
    --model_name_or_path output/reward_model__8__1234567890 \
    --dataset_name allenai/llama-3.1-tulu-3-8b-preference-mixture \
    --split test
```

#### 5. Upload to HuggingFace Hub (Optional)

```bash
python scripts/train.py --config config/default.yaml \
    --push_to_hub --hf_repo_id your-org/your-reward-model
```

### Training Metrics

During training, the following metrics are logged:

| Metric | Description |
|--------|-------------|
| `train/rm/accuracy` | How often the model ranks chosen > rejected |
| `train/rm/loss` | Bradley-Terry ranking loss |
| `train/rm/chosen_rewards` | Mean reward for chosen responses |
| `train/rm/rejected_rewards` | Mean reward for rejected responses |
| `train/rm/reward_margin` | Mean gap between chosen and rejected rewards |

### Key Implementation Details

- **Loss function**: `-log(sigmoid(r_chosen - r_rejected))` (Bradley-Terry pairwise ranking)
- **Dropout disabled**: All dropout layers are set to 0 for training stability
- **Score head initialization**: Weights initialized with `std = 1/sqrt(hidden_size + 1)`
- **Efficient forward pass**: Chosen and rejected sequences are concatenated into a single batch for one forward pass

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase follows standard Python conventions with type hints on all function signatures and docstrings on all public functions.

---

## References

- [Open Instruct Repository](https://github.com/allenai/open-instruct) - Original implementation
- [Tulu 3 Paper](https://arxiv.org/abs/2411.15124) - Full post-training pipeline
- [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325) - Score head initialization reference
- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/pdf/1909.08593) - Dropout disabling rationale
- [Open Instruct Documentation](https://allenai.github.io/open-instruct/)

---

## License

This project is based on [Allen AI's Open Instruct](https://github.com/allenai/open-instruct), licensed under the Apache License 2.0.
