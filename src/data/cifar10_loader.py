"""
Data loading and preprocessing module for CIFAR-10 dataset.

This module handles:
- Downloading and loading CIFAR-10 dataset
- Preprocessing and normalization
- Creating train/test dataloaders with configurable batch sizes
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from typing import Tuple, Optional


class CIFAR10DataLoader:
    """
    Handles CIFAR-10 dataset loading and preprocessing.
    
    Args:
        data_dir: Directory to store/load CIFAR-10 data
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes for data loading
        validation_split: Fraction of training data to use for validation (0.0-1.0)
    """
    
    # CIFAR-10 statistics for normalization (precomputed)
    CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR10_STD = (0.2470, 0.2435, 0.2616)
    
    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        num_workers: int = 4,
        validation_split: float = 0.1
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.validation_split = validation_split
        
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def get_transforms(self, train: bool = True) -> transforms.Compose:
        """
        Get data augmentation and normalization transforms.
        
        Args:
            train: If True, apply augmentation; if False, only apply normalization
            
        Returns:
            Composed transform pipeline
        """
        if train:
            # Training: apply augmentation
            transform_list = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.CIFAR10_MEAN,
                    std=self.CIFAR10_STD
                ),
            ]
        else:
            # Test/validation: no augmentation, only normalization
            transform_list = [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.CIFAR10_MEAN,
                    std=self.CIFAR10_STD
                ),
            ]
        
        return transforms.Compose(transform_list)
    
    def prepare_data(self) -> None:
        """
        Download and prepare CIFAR-10 dataset.
        Splits training data into train and validation sets.
        """
        # Download datasets
        print("Loading CIFAR-10 training dataset...")
        full_train_dataset = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.get_transforms(train=True)
        )
        
        print("Loading CIFAR-10 test dataset...")
        self.test_dataset = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=False,
            download=True,
            transform=self.get_transforms(train=False)
        )
        
        # Split training data into train and validation
        train_size = int(len(full_train_dataset) * (1 - self.validation_split))
        val_size = len(full_train_dataset) - train_size
        
        self.train_dataset, self.val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        print(f"Dataset sizes:")
        print(f"  Training: {len(self.train_dataset)}")
        print(f"  Validation: {len(self.val_dataset)}")
        print(f"  Test: {len(self.test_dataset)}")
    
    def get_loaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create and return train, validation, and test dataloaders.
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        if self.train_dataset is None:
            self.prepare_data()
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        return self.train_loader, self.val_loader, self.test_loader
    
    def get_class_names(self) -> Tuple[str, ...]:
        """Get CIFAR-10 class names."""
        return ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


if __name__ == "__main__":
    # Test data loader
    loader = CIFAR10DataLoader(data_dir="./data", batch_size=128)
    train_loader, val_loader, test_loader = loader.get_loaders()
    
    print(f"\nDataloader verification:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Verify shapes
    for images, labels in train_loader:
        print(f"  Batch shape: {images.shape}, Labels shape: {labels.shape}")
        break
