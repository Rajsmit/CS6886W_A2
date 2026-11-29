"""
MobileNet-v2 model implementation for CIFAR-10.

This module wraps the torchvision MobileNet-v2 and adapts it for CIFAR-10 classification.
Provides utilities for model loading, parameter counting, and structure inspection.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Tuple


class MobileNetV2CIFAR10(nn.Module):
    """
    MobileNet-v2 adapted for CIFAR-10 classification.
    
    The standard MobileNet-v2 is designed for ImageNet (1000 classes).
    This module adapts it for CIFAR-10 (10 classes) by:
    - Using pre-trained weights (optional)
    - Replacing the final classification head
    """
    
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        """
        Initialize MobileNet-v2 for CIFAR-10.
        
        Args:
            num_classes: Number of output classes (default: 10 for CIFAR-10)
            pretrained: Whether to use pretrained ImageNet weights
        """
        super(MobileNetV2CIFAR10, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        # Load MobileNet-v2 from torchvision
        self.mobilenet = models.mobilenet_v2(pretrained=pretrained)
        
        # Replace the final classifier for CIFAR-10
        # Original: 1280 features -> 1000 classes
        # Modified: 1280 features -> 10 classes
        in_features = self.mobilenet.classifier[-1].in_features
        self.mobilenet.classifier[-1] = nn.Linear(in_features, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MobileNet-v2.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        return self.mobilenet(x)
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get detailed information about the model.
        
        Returns:
            Dictionary containing model statistics
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": non_trainable_params,
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
        }
    
    def print_summary(self) -> None:
        """Print a summary of the model architecture and parameters."""
        info = self.get_model_info()
        
        print("\n" + "="*60)
        print("MobileNet-v2 for CIFAR-10 Summary")
        print("="*60)
        print(f"Number of classes: {info['num_classes']}")
        print(f"Pretrained weights: {info['pretrained']}")
        print(f"\nParameters:")
        print(f"  Total: {info['total_parameters']:,}")
        print(f"  Trainable: {info['trainable_parameters']:,}")
        print(f"  Non-trainable: {info['non_trainable_parameters']:,}")
        print("="*60 + "\n")


def get_mobilenetv2(num_classes: int = 10, pretrained: bool = True) -> MobileNetV2CIFAR10:
    """
    Convenience function to create a MobileNet-v2 model for CIFAR-10.
    
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        
    Returns:
        MobileNetV2CIFAR10 model instance
    """
    return MobileNetV2CIFAR10(num_classes=num_classes, pretrained=pretrained)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total_parameters, trainable_parameters)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Test model instantiation and properties
    model = get_mobilenetv2(num_classes=10, pretrained=True)
    model.print_summary()
    
    # Test forward pass with dummy input
    dummy_input = torch.randn(1, 3, 224, 224)  # ImageNet size
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values (logits): {output[0, :5]}...")  # Show first 5 logits
