"""
Compression script for applying custom quantization to trained model.

This script:
1. Loads a trained model from checkpoint
2. Applies custom quantization with various configurations
3. Evaluates compressed model performance
4. Logs compression statistics and accuracy trade-offs

Usage:
    python compress.py
"""

import torch
import json
import argparse
import copy
from pathlib import Path
from datetime import datetime, timezone
from typing import Callable, List, Optional, Union

from src.data.cifar10_loader import CIFAR10DataLoader
from src.models.mobilenetv2 import get_mobilenetv2
from src.evaluation.evaluator import Evaluator
from src.compression.quantizer import QuantizationConfig, ModelCompressor
from src.utils.config import Config, set_random_seed, get_device
from src.evaluation.compression_results import save_compression_summary
from src.utils.experiment_tracking import log_wandb_experiment


def run_compression_experiments(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    bit_widths: List[int],
    symmetric: bool = True,
    per_channel: bool = False,
    activation_bit_widths: Optional[List[int]] = None,
    activation_symmetric: bool = False,
    on_experiment: Optional[Callable[[dict, dict], None]] = None
) -> dict:
    """
    Run compression experiments with different bit widths.
    
    Args:
        model: Trained model to compress
        test_loader: Test data loader for evaluation
        device: Device to use
        bit_widths: List of bit widths to try
        symmetric: Whether to use symmetric quantization
        per_channel: Whether to use per-channel weight quantization
        activation_bit_widths: Activation widths to sweep; None disables activation packing
        activation_symmetric: Use symmetric rather than asymmetric activation ranges
        on_experiment: Optional callback for incremental result persistence/logging
        
    Returns:
        Dictionary with results from all experiments
    """
    
    if not bit_widths or activation_bit_widths == []:
        raise ValueError("Compression sweeps must contain at least one configuration.")
    for weight in bit_widths:
        for activation in (activation_bit_widths if activation_bit_widths is not None else [8]):
            QuantizationConfig(bit_width=weight, activation_bit_width=activation)
    results = {
        "experiments": [],
        "compression_summary": {}
    }
    
    evaluator = Evaluator(model, device)
    
    # Baseline (uncompressed)
    print("\n" + "="*70)
    print("Baseline: Uncompressed Model")
    print("="*70)
    baseline_eval = evaluator.evaluate_accuracy(test_loader)
    baseline_memory = evaluator.get_model_memory_footprint()['total_memory_mb']
    baseline_accuracy = baseline_eval['overall_accuracy']
    
    results["baseline"] = {
        "memory_mb": baseline_memory,
        "accuracy": baseline_accuracy,
        "test_samples": baseline_eval["total_samples"]
    }
    
    print(f"\nBaseline - Accuracy: {baseline_accuracy:.2f}%, Memory: {baseline_memory:.4f} MB")
    
    # Compression experiments
    settings = [(weight, activation) for weight in bit_widths
                for activation in (activation_bit_widths if activation_bit_widths is not None else [None])]
    if len(settings) != len(set(settings)):
        raise ValueError("Compression settings must be unique.")
    for bit_width, activation_bits in settings:
        set_random_seed(Config.SEED)
        print("\n" + "="*70)
        print(f"Compression: {bit_width}-bit {'Symmetric' if symmetric else 'Asymmetric'} "
              f"{'Per-Channel' if per_channel else 'Per-Layer'}; "
              f"Activations: {activation_bits if activation_bits is not None else 'disabled'}")
        print("="*70)
        
        # Every experiment starts from the supplied baseline, not quantized weights.
        model_copy = copy.deepcopy(model).to(device)
        
        # Create compression config
        quant_config = QuantizationConfig(
            bit_width=bit_width,
            symmetric=symmetric,
            per_channel=per_channel,
            quantize_weights=True,
            quantize_activations=activation_bits is not None,
            activation_bit_width=activation_bits if activation_bits is not None else 8,
            activation_symmetric=activation_symmetric
        )
        
        # Compress
        compressor = ModelCompressor(model_copy, quant_config)
        compressed_model = compressor.compress_weights()
        
        # Evaluate compressed model
        evaluator_comp = Evaluator(compressed_model, device)
        eval_compressed = evaluator_comp.evaluate_accuracy(test_loader)
        compression_stats = compressor.get_compression_stats()
        
        compressed_memory = evaluator_comp.get_model_memory_footprint()['total_memory_mb']
        compressed_accuracy = eval_compressed['overall_accuracy']
        if eval_compressed["total_samples"] != baseline_eval["total_samples"]:
            raise ValueError("Baseline and compression runs evaluated different sample counts.")
        compression_ratio = compression_stats['size_stats']['compression_ratio']
        
        # Store results
        exp_result = {
            "bit_width": bit_width,
            "activation_bit_width": activation_bits,
            "symmetric": symmetric,
            "per_channel": per_channel,
            "original_memory_mb": baseline_memory,
            "compressed_memory_mb": compressed_memory,
            "compression_ratio": compression_ratio,
            "baseline_accuracy": baseline_accuracy,
            "compressed_accuracy": compressed_accuracy,
            "accuracy_loss": baseline_accuracy - compressed_accuracy,
            "test_samples": eval_compressed["total_samples"],
            "seed": Config.SEED,
            "compression_stats": compression_stats
        }
        
        results["experiments"].append(exp_result)
        if on_experiment is not None:
            on_experiment(exp_result, results)
        
        print(f"\nResults:")
        print(f"  Compression Ratio: {compression_ratio:.4f}x")
        print(f"  Memory: {baseline_memory:.4f} MB -> {compressed_memory:.4f} MB")
        print(f"  Accuracy: {baseline_accuracy:.2f}% -> {compressed_accuracy:.2f}% "
              f"(Loss: {baseline_accuracy - compressed_accuracy:.2f}%)")
        del evaluator_comp, compressor, compressed_model, model_copy
    
    return results


def save_compression_results(results: dict, output_dir: Union[str, Path] = "./results",
                             filename: str = "packed_compression_results.json") -> None:
    """
    Save compression results to JSON file.
    
    Args:
        results: Results dictionary from experiments
        output_dir: Directory to save results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / filename
    
    temporary = output_file.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, allow_nan=False)
    temporary.replace(output_file)
    
    print(f"\nSaved compression results to {output_file}")


def main():
    """Main compression pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-bits", type=int, nargs="+", default=Config.BIT_WIDTHS)
    parser.add_argument("--activation-bits", type=int, nargs="+", default=[8])
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--per-channel", action="store_true", default=Config.PER_CHANNEL_QUANTIZATION)
    parser.add_argument("--asymmetric-weights", action="store_true")
    parser.add_argument("--symmetric-activations", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path(Config.CHECKPOINT_DIR) / "best.pt")
    parser.add_argument("--output-dir", type=Path, default=Path(Config.RESULT_DIR))
    parser.add_argument("--wandb-mode", choices=["disabled", "offline", "online"], default="disabled")
    parser.add_argument("--wandb-project", default="mobilenetv2-cifar10-compression")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-group", default=None)
    args = parser.parse_args()
    for weight in args.weight_bits:
        for activation in args.activation_bits:
            QuantizationConfig(bit_width=weight, activation_bit_width=activation)
    
    print("\n" + "="*70)
    print("MODEL COMPRESSION PIPELINE")
    print("="*70)
    
    # Setup
    set_random_seed(Config.SEED)
    device = get_device()
    
    print("\n" + "="*70)
    print("Loading Data")
    print("="*70)
    
    # Load test data
    data_loader = CIFAR10DataLoader(
        data_dir=Config.DATA_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS
    )
    _, _, test_loader = data_loader.get_loaders()
    
    print("\n" + "="*70)
    print("Loading Trained Model")
    print("="*70)
    
    # Initialize model
    model = get_mobilenetv2(
        num_classes=Config.NUM_CLASSES,
        pretrained=False
    )
    
    # Load trained weights
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    del checkpoint
    
    print(f"Loaded checkpoint: {args.checkpoint}")
    
    print("\n" + "="*70)
    print("Running Compression Experiments")
    print("="*70)
    
    group = args.wandb_group or datetime.now(timezone.utc).strftime("q3-%Y%m%d-%H%M%S")
    expected_runs = len(args.weight_bits) * (1 if args.weights_only else len(args.activation_bits))

    def record_experiment(experiment: dict, current_results: dict) -> None:
        # Preserve completed evaluations even if a later run or W&B logging fails.
        save_compression_results(current_results, args.output_dir)
        chart = None
        if len(current_results["experiments"]) == expected_runs:
            chart = save_compression_summary(current_results, args.output_dir)
        if args.wandb_mode != "disabled":
            experiment["wandb"] = log_wandb_experiment(
                experiment, args.wandb_project, args.wandb_entity, group,
                args.output_dir, args.wandb_mode, chart,
            )
            save_compression_results(current_results, args.output_dir)

    # Run experiments
    results = run_compression_experiments(
        model=model,
        test_loader=test_loader,
        device=device,
        bit_widths=args.weight_bits,
        symmetric=False if args.asymmetric_weights else Config.SYMMETRIC_QUANTIZATION,
        per_channel=args.per_channel,
        activation_bit_widths=None if args.weights_only else args.activation_bits,
        activation_symmetric=args.symmetric_activations,
        on_experiment=record_experiment
    )
    
    # Save results
    save_compression_results(results, args.output_dir)
    
    # Print summary
    print("\n" + "="*70)
    print("Compression Summary")
    print("="*70)
    print(f"{'Weight/Act bits':<18} {'Memory (MiB)':<20} {'Accuracy':<15} {'Compression Ratio':<20}")
    print("-"*70)
    
    for exp in results["experiments"]:
        bits = f"{exp['bit_width']}/{exp['activation_bit_width'] or 'off'}"
        print(f"{bits:<18} "
              f"{exp['compressed_memory_mb']:.4f} MB{'':<8} "
              f"{exp['compressed_accuracy']:.2f}% {'':<7} "
              f"{exp['compression_ratio']:.4f}x")
    
    print("="*70)


if __name__ == "__main__":
    main()
