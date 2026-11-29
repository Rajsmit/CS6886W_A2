"""
Utility functions and helpers for the project.

Provides:
- Configuration management
- Logging setup
- Device detection
- Random seed setting
- File/directory utilities
"""

import torch
import torch.nn as nn
import numpy as np
import random
from pathlib import Path
import logging
from typing import Optional


class Config:
    """
    Configuration class for training and compression parameters.
    
    This provides a centralized place to manage all hyperparameters
    and configuration options for reproducibility.
    """
    
    # Data configuration
    DATA_DIR = "./data"
    BATCH_SIZE = 128
    NUM_WORKERS = 4
    VALIDATION_SPLIT = 0.1
    
    # Model configuration
    NUM_CLASSES = 10
    PRETRAINED = True
    
    # Training configuration
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    WARMUP_EPOCHS = 0
    
    # Compression configuration
    BIT_WIDTHS = [8, 7, 6, 5, 4]
    SYMMETRIC_QUANTIZATION = True
    PER_CHANNEL_QUANTIZATION = False
    
    # Device configuration
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Checkpoint and output paths
    CHECKPOINT_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    RESULT_DIR = "./results"
    
    # Reproducibility
    SEED = 42
    
    @classmethod
    def print_config(cls) -> None:
        """Print all configuration values."""
        print("\n" + "="*70)
        print("Configuration")
        print("="*70)
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                print(f"{key:30s}: {value}")
        print("="*70 + "\n")


def setup_logger(
    name: str = "training",
    log_dir: str = "./logs"
) -> logging.Logger:
    """
    Setup a logger for the project.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        
    Returns:
        Configured logger instance
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # File handler
    file_handler = logging.FileHandler(log_dir / f"{name}.log")
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed} for reproducibility")


def get_device() -> torch.device:
    """
    Get the appropriate device (CUDA if available, else CPU).
    
    Returns:
        torch.device object
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU")
    
    return device


def print_device_info() -> None:
    """Print information about available computation devices."""
    print("\n" + "="*70)
    print("Device Information")
    print("="*70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    print(f"CPU cores: {torch.get_num_threads()}")
    print("="*70 + "\n")


def create_directories() -> None:
    """Create necessary directories for the project."""
    dirs = [
        Config.CHECKPOINT_DIR,
        Config.LOG_DIR,
        Config.RESULT_DIR,
        Config.DATA_DIR
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print(f"Created/verified directories:")
    for dir_path in dirs:
        print(f"  - {dir_path}")


def count_model_parameters(model: nn.Module) -> dict:
    """
    Count parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": non_trainable_params,
        "total_mb": round(total_params * 4 / (1024 ** 2), 2)  # Assuming float32
    }


def save_config(config: Config, output_path: str) -> None:
    """
    Save configuration to a file.
    
    Args:
        config: Configuration object
        output_path: Path to save configuration
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    config_dict = {
        key: value for key, value in config.__dict__.items()
        if not key.startswith('_') and not callable(value)
    }
    
    import json
    with open(output_path, 'w') as f:
        json.dump(config_dict, f, indent=4, default=str)
    
    print(f"Saved configuration to {output_path}")


if __name__ == "__main__":
    print("Utility module loaded successfully")
    
    # Test utilities
    print_device_info()
    set_random_seed(42)
    Config.print_config()
