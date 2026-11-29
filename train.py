"""
Main training script for Assignment 2.

This script orchestrates the training pipeline:
1. Load CIFAR-10 data
2. Initialize MobileNet-v2 model
3. Train the model
4. Evaluate on test set
5. Save results

Usage:
    python train.py
"""

import sys
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data.cifar10_loader import CIFAR10DataLoader
from models.mobilenetv2 import get_mobilenetv2
from training.trainer import Trainer
from evaluation.evaluator import Evaluator
from utils.config import Config, set_random_seed, get_device, create_directories, print_device_info


def main():
    """Main training pipeline."""
    
    # Print configuration
    print_device_info()
    Config.print_config()
    
    # Setup
    set_random_seed(Config.SEED)
    create_directories()
    device = get_device()
    
    print("\n" + "="*70)
    print("STEP 1: Loading Data")
    print("="*70)
    
    # Load data
    data_loader = CIFAR10DataLoader(
        data_dir=Config.DATA_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        validation_split=Config.VALIDATION_SPLIT
    )
    train_loader, val_loader, test_loader = data_loader.get_loaders()
    
    print("\n" + "="*70)
    print("STEP 2: Initializing Model")
    print("="*70)
    
    # Initialize model
    model = get_mobilenetv2(
        num_classes=Config.NUM_CLASSES,
        pretrained=Config.PRETRAINED
    )
    model = model.to(device)
    model.print_summary()
    
    print("\n" + "="*70)
    print("STEP 3: Training Model")
    print("="*70)
    
    # Train model
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=Config.CHECKPOINT_DIR
    )
    
    train_history = trainer.train(
        num_epochs=Config.NUM_EPOCHS,
        learning_rate=Config.LEARNING_RATE,
        momentum=Config.MOMENTUM,
        weight_decay=Config.WEIGHT_DECAY,
        warmup_epochs=Config.WARMUP_EPOCHS
    )
    
    print("\n" + "="*70)
    print("STEP 4: Loading Best Checkpoint")
    print("="*70)
    
    # Load best checkpoint
    trainer.load_checkpoint(best=True)
    
    print("\n" + "="*70)
    print("STEP 5: Evaluating on Test Set")
    print("="*70)
    
    # Evaluate on test set
    evaluator = Evaluator(model=model, device=device)
    evaluation_results = evaluator.full_evaluation(
        test_loader=test_loader,
        num_classes=Config.NUM_CLASSES,
        measure_time=True
    )
    
    print("\n" + "="*70)
    print("Training Pipeline Complete!")
    print("="*70)
    print(f"Best Validation Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Test Accuracy: {evaluation_results['accuracy']['overall_accuracy']:.2f}%")
    print(f"Model Memory: {evaluation_results['memory']['total_memory_mb']:.4f} MB")
    print("="*70)
    
    return model, train_history, evaluation_results


if __name__ == "__main__":
    model, train_history, eval_results = main()
