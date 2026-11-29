"""
Configuration management for MobileNet-v2 training and compression.
Centralized configuration to control all hyperparameters and paths.
"""

import os
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    
    dataset_name: str = "CIFAR10"
    dataset_root: str = "./data"
    num_workers: int = 4
    batch_size: int = 128
    test_batch_size: int = 256
    
    # Normalization parameters for CIFAR-10
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010)
    
    # Image size
    image_size: int = 32
    crop_size: int = 32
    
    # Data augmentation
    use_augmentation: bool = True
    random_crop_padding: int = 4
    horizontal_flip_prob: float = 0.5


@dataclass
class ModelConfig:
    """Configuration for MobileNet-v2 architecture."""
    
    num_classes: int = 10
    width_multiplier: float = 1.0  # Can be 0.5, 0.75, 1.0, 1.4, etc.
    input_size: int = 32  # CIFAR-10 image size
    round_nearest: int = 8
    dropout_rate: float = 0.2
    
    # BatchNorm settings
    bn_momentum: float = 0.1
    bn_epsilon: float = 1e-5


@dataclass
class TrainingConfig:
    """Configuration for training process."""
    
    num_epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    
    # Learning rate schedule
    lr_schedule: str = "cosine"  # "cosine", "step", "exponential"
    lr_min: float = 1e-5
    
    # Step LR config (if using step schedule)
    step_size: int = 50
    step_gamma: float = 0.1
    
    # Optimization
    optimizer: str = "SGD"  # "SGD", "Adam"
    nesterov: bool = True
    
    # Random seed
    seed: int = 42
    
    # Device
    device: str = "cuda"  # "cuda" or "cpu"
    
    # Checkpoint
    checkpoint_dir: str = "./checkpoints"
    best_model_path: str = "./checkpoints/best_model.pth"
    
    # Logging
    log_interval: int = 50  # Print metrics every N batches


@dataclass
class CompressionConfig:
    """Configuration for model compression."""
    
    # Quantization settings
    weight_bits: int = 8  # Number of bits for weight quantization
    activation_bits: int = 8  # Number of bits for activation quantization
    
    # Compression method
    compression_method: str = "uniform_quantization"  # "uniform_quantization", etc.
    
    # Which layers to compress
    compress_conv_layers: bool = True
    compress_fc_layers: bool = True
    compress_activations: bool = True
    
    # Quantization statistics (computed during calibration)
    use_running_stats: bool = True
    num_calibration_batches: int = 32
    
    # Storage overhead tracking
    track_storage_overhead: bool = True


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""
    
    batch_size: int = 256
    num_workers: int = 4
    compute_activation_stats: bool = True
    activation_sample_size: int = 1024  # Sample size for activation measurement


class Config:
    """Main configuration class combining all sub-configs."""
    
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.compression = CompressionConfig()
        self.evaluation = EvaluationConfig()
    
    def save(self, path: str) -> None:
        """Save configuration to a text file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(str(self))
    
    def __str__(self) -> str:
        """String representation of the configuration."""
        result = []
        result.append("=" * 60)
        result.append("DATA CONFIGURATION")
        result.append("=" * 60)
        result.append(str(self.data))
        result.append("\n" + "=" * 60)
        result.append("MODEL CONFIGURATION")
        result.append("=" * 60)
        result.append(str(self.model))
        result.append("\n" + "=" * 60)
        result.append("TRAINING CONFIGURATION")
        result.append("=" * 60)
        result.append(str(self.training))
        result.append("\n" + "=" * 60)
        result.append("COMPRESSION CONFIGURATION")
        result.append("=" * 60)
        result.append(str(self.compression))
        result.append("\n" + "=" * 60)
        result.append("EVALUATION CONFIGURATION")
        result.append("=" * 60)
        result.append(str(self.evaluation))
        return "\n".join(result)


# Global configuration instance
_config = None


def get_config() -> Config:
    """Get or create the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config) -> None:
    """Set a custom configuration instance."""
    global _config
    _config = config
