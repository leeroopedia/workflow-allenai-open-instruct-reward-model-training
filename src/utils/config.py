"""
Configuration loading and validation.

Supports loading configuration from YAML files with command-line overrides.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def merge_config_with_args(config: dict, args: dict) -> dict:
    """Merge a config dictionary with command-line argument overrides.

    Command-line arguments take precedence. Keys with None values in args
    are skipped (treated as unset).

    Args:
        config: Base configuration dictionary.
        args: Override values from command-line arguments.

    Returns:
        Merged configuration dictionary.
    """
    merged = {}
    for section_key, section_val in config.items():
        if isinstance(section_val, dict):
            merged[section_key] = dict(section_val)
        else:
            merged[section_key] = section_val

    for key, value in args.items():
        if value is not None:
            # Support dotted keys like "training.learning_rate"
            parts = key.split(".")
            target = merged
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value

    return merged
