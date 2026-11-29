"""
Training module for MobileNet-v2 on CIFAR-10.

This module handles:
- Training loop with loss computation
- Validation during training
- Checkpoint management
- Metrics tracking and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Tuple, Optional
import time
import json
from datetime import datetime


class Trainer:
    """
    Trainer class for training models on CIFAR-10.
    
    Handles training loops, validation, checkpointing, and metrics tracking.
    
    Args:
        model: Neural network model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to train on ('cuda' or 'cpu')
        checkpoint_dir: Directory to save checkpoints
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        checkpoint_dir: str = "./checkpoints"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.train_history = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": []
        }
    
    def setup_optimizer(
        self,
        learning_rate: float = 0.001,
        momentum: float = 0.9,
        weight_decay: float = 1e-4
    ) -> optim.SGD:
        """
        Setup optimizer for training.
        
        Args:
            learning_rate: Initial learning rate
            momentum: Momentum for SGD
            weight_decay: L2 regularization coefficient
            
        Returns:
            Configured optimizer
        """
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )
        return optimizer
    
    def setup_scheduler(
        self,
        optimizer: optim.Optimizer,
        total_epochs: int,
        warmup_epochs: int = 0
    ) -> optim.lr_scheduler.LambdaLR:
        """
        Setup learning rate scheduler.
        
        Args:
            optimizer: Optimizer to schedule
            total_epochs: Total number of training epochs
            warmup_epochs: Number of warmup epochs
            
        Returns:
            Configured learning rate scheduler
        """
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # Linear warmup
                return (epoch + 1) / warmup_epochs
            else:
                # Cosine annealing after warmup
                progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                return 0.5 * (1 + torch.cos(torch.tensor(3.14159 * progress)))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return scheduler
    
    def train_epoch(self, optimizer: optim.Optimizer) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            optimizer: Optimizer to use for weight updates
            
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            
            # Progress logging
            if (batch_idx + 1) % 50 == 0:
                accuracy = 100.0 * correct / total
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}: "
                      f"Loss={avg_loss:.4f}, Acc={accuracy:.2f}%")
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = 100.0 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model on validation set.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(targets).sum().item()
                total += targets.size(0)
        
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = 100.0 * correct / total
        
        return epoch_loss, epoch_acc
    
    def save_checkpoint(self, epoch: int, optimizer: optim.Optimizer, is_best: bool = False) -> None:
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch number
            optimizer: Optimizer state to save
            is_best: Whether this is the best checkpoint so far
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "train_history": self.train_history
        }
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"  Saved best checkpoint to {best_path}")
    
    def train(
        self,
        num_epochs: int = 100,
        learning_rate: float = 0.001,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 0
    ) -> Dict:
        """
        Main training loop.
        
        Args:
            num_epochs: Number of epochs to train
            learning_rate: Initial learning rate
            momentum: Momentum for SGD
            weight_decay: L2 regularization coefficient
            warmup_epochs: Number of warmup epochs
            
        Returns:
            Dictionary with training history and results
        """
        print("\n" + "="*70)
        print("Starting Training")
        print("="*70)
        print(f"Model device: {self.device}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"Momentum: {momentum}")
        print(f"Weight decay: {weight_decay}")
        print("="*70 + "\n")
        
        optimizer = self.setup_optimizer(learning_rate, momentum, weight_decay)
        scheduler = self.setup_scheduler(optimizer, num_epochs, warmup_epochs)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # Training phase
            train_loss, train_acc = self.train_epoch(optimizer)
            
            # Validation phase
            val_loss, val_acc = self.validate()
            
            # Learning rate scheduling
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Update history
            self.train_history["loss"].append(train_loss)
            self.train_history["accuracy"].append(train_acc)
            self.train_history["val_loss"].append(val_loss)
            self.train_history["val_accuracy"].append(val_acc)
            self.train_history["learning_rate"].append(current_lr)
            
            # Check if best
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
            
            # Save checkpoint
            self.save_checkpoint(epoch, optimizer, is_best)
            
            # Logging
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch {epoch+1}/{num_epochs} - Time: {epoch_time:.2f}s")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"  LR: {current_lr:.6f} | Best Val Acc: {self.best_val_acc:.2f}% (Epoch {self.best_epoch+1})")
            print()
        
        total_time = time.time() - start_time
        
        print("="*70)
        print(f"Training Complete! Total time: {total_time/60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}% (Epoch {self.best_epoch+1})")
        print("="*70 + "\n")
        
        return self.train_history
    
    def load_checkpoint(self, checkpoint_path: str = None, best: bool = True) -> None:
        """
        Load a saved checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint (if None, loads best.pt or latest.pt)
            best: If checkpoint_path is None, load best.pt if True, else latest.pt
        """
        if checkpoint_path is None:
            checkpoint_path = "best.pt" if best else "latest.pt"
            checkpoint_path = self.checkpoint_dir / checkpoint_path
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.train_history = checkpoint.get("train_history", {})
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        
        print(f"Loaded checkpoint from {checkpoint_path}")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
