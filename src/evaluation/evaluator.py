"""
Evaluation module for model assessment on CIFAR-10.

This module provides:
- Accuracy evaluation on test/validation sets
- Per-class accuracy metrics
- Confusion matrix computation
- Memory footprint analysis
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Tuple, List
from pathlib import Path
import json
import psutil
import sys


class Evaluator:
    """
    Evaluator class for assessing model performance.
    
    Args:
        model: Neural network model to evaluate
        device: Device to evaluate on ('cuda' or 'cpu')
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
    
    def evaluate_accuracy(
        self,
        test_loader: DataLoader,
        num_classes: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate model accuracy on test set.
        
        Args:
            test_loader: DataLoader for test data
            num_classes: Number of classes
            
        Returns:
            Dictionary with overall and per-class accuracies
        """
        self.model.eval()
        
        correct_per_class = torch.zeros(num_classes)
        total_per_class = torch.zeros(num_classes)
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                # Update total metrics
                total_correct += predicted.eq(targets).sum().item()
                total_samples += targets.size(0)
                
                # Update per-class metrics
                for c in range(num_classes):
                    class_mask = targets == c
                    correct_per_class[c] += predicted[class_mask].eq(targets[class_mask]).sum().item()
                    total_per_class[c] += class_mask.sum().item()
        
        # Compute accuracies
        overall_accuracy = 100.0 * total_correct / total_samples
        
        per_class_accuracy = {}
        for c in range(num_classes):
            if total_per_class[c] > 0:
                per_class_accuracy[f"class_{c}"] = 100.0 * correct_per_class[c] / total_per_class[c]
            else:
                per_class_accuracy[f"class_{c}"] = 0.0
        
        return {
            "overall_accuracy": overall_accuracy,
            "per_class_accuracy": per_class_accuracy,
            "total_correct": int(total_correct),
            "total_samples": int(total_samples)
        }
    
    def get_confusion_matrix(
        self,
        test_loader: DataLoader,
        num_classes: int = 10
    ) -> np.ndarray:
        """
        Compute confusion matrix.
        
        Args:
            test_loader: DataLoader for test data
            num_classes: Number of classes
            
        Returns:
            Confusion matrix as numpy array
        """
        self.model.eval()
        
        confusion_matrix = np.zeros((num_classes, num_classes))
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                
                for t, p in zip(targets.cpu().numpy(), predicted.cpu().numpy()):
                    confusion_matrix[t, p] += 1
        
        return confusion_matrix
    
    def get_model_memory_footprint(self) -> Dict[str, float]:
        """
        Calculate model memory footprint (in-memory size).
        
        This computes the size of model parameters and buffers in memory,
        NOT the disk size after serialization.
        
        Returns:
            Dictionary with memory statistics in MB
        """
        total_params = 0
        total_buffers = 0
        
        for param in self.model.parameters():
            # Size in bytes = numel() * element_size
            total_params += param.numel() * param.element_size()
        
        for buffer in self.model.buffers():
            total_buffers += buffer.numel() * buffer.element_size()
        
        # Convert to MB
        total_params_mb = total_params / (1024 ** 2)
        total_buffers_mb = total_buffers / (1024 ** 2)
        total_memory_mb = total_params_mb + total_buffers_mb
        
        return {
            "parameters_mb": round(total_params_mb, 4),
            "buffers_mb": round(total_buffers_mb, 4),
            "total_memory_mb": round(total_memory_mb, 4),
            "total_bytes": total_params + total_buffers
        }
    
    def measure_inference_time(
        self,
        test_loader: DataLoader,
        num_batches: int = None
    ) -> Dict[str, float]:
        """
        Measure inference time on test batches.
        
        Args:
            test_loader: DataLoader for test data
            num_batches: Number of batches to measure (None for all)
            
        Returns:
            Dictionary with timing statistics in milliseconds
        """
        self.model.eval()
        
        times = []
        batch_count = 0
        
        with torch.no_grad():
            for inputs, _ in test_loader:
                if num_batches is not None and batch_count >= num_batches:
                    break
                
                inputs = inputs.to(self.device)
                
                # Warm up
                if batch_count == 0:
                    _ = self.model(inputs)
                
                # Measure
                if torch.cuda.is_available() and self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if start is not None:
                    start.record()
                
                import time
                start_time = time.time() if start is None else None
                _ = self.model(inputs)
                end_time = time.time() if start is None else None
                
                if start is not None:
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end))  # GPU time in ms
                else:
                    times.append((end_time - start_time) * 1000)  # CPU time in ms
                
                batch_count += 1
        
        times = np.array(times)
        
        return {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "num_batches": int(batch_count)
        }
    
    def full_evaluation(
        self,
        test_loader: DataLoader,
        num_classes: int = 10,
        measure_time: bool = True
    ) -> Dict:
        """
        Perform full evaluation of the model.
        
        Args:
            test_loader: DataLoader for test data
            num_classes: Number of classes
            measure_time: Whether to measure inference time
            
        Returns:
            Dictionary with all evaluation metrics
        """
        print("\n" + "="*70)
        print("Evaluating Model")
        print("="*70)
        
        # Accuracy evaluation
        print("Computing accuracy metrics...")
        accuracy_metrics = self.evaluate_accuracy(test_loader, num_classes)
        
        # Memory footprint
        print("Computing memory footprint...")
        memory_metrics = self.get_model_memory_footprint()
        
        # Inference time (optional)
        timing_metrics = {}
        if measure_time:
            print("Measuring inference time...")
            timing_metrics = self.measure_inference_time(test_loader, num_batches=10)
        
        # Confusion matrix
        print("Computing confusion matrix...")
        cm = self.get_confusion_matrix(test_loader, num_classes)
        
        results = {
            "accuracy": accuracy_metrics,
            "memory": memory_metrics,
            "timing": timing_metrics,
            "confusion_matrix": cm.tolist()
        }
        
        print("="*70)
        print(f"Overall Accuracy: {accuracy_metrics['overall_accuracy']:.2f}%")
        print(f"Model Memory: {memory_metrics['total_memory_mb']:.4f} MB")
        if timing_metrics:
            print(f"Mean Inference Time: {timing_metrics['mean_ms']:.2f} ms")
        print("="*70 + "\n")
        
        return results
    
    def save_evaluation_results(self, results: Dict, output_path: str) -> None:
        """
        Save evaluation results to JSON file.
        
        Args:
            results: Evaluation results dictionary
            output_path: Path to save results
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"Saved evaluation results to {output_path}")


if __name__ == "__main__":
    # Test evaluator (requires model and test_loader)
    print("Evaluator module loaded successfully")
