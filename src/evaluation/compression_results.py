"""Scalar comparison exports and a local parallel-coordinates preview."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def experiment_metrics(result: dict) -> dict:
    stats = result["compression_stats"]["size_stats"]
    activations = stats["activations"]
    return {
        "test_accuracy": result["compressed_accuracy"],
        "baseline_accuracy": result["baseline_accuracy"],
        "accuracy_drop_pp": result["accuracy_loss"],
        "test_samples": result["test_samples"],
        "model_memory_mib": stats["total_compressed_size_mb"],
        "model_compression_ratio": stats["compression_ratio"],
        "weight_compression_ratio": stats["weight_compression_ratio"],
        "activation_boundary_ratio": activations.get("activation_compression_ratio"),
        "weight_metadata_bytes": stats["overhead_bytes"],
        "activation_metadata_bytes": activations.get("metadata_bytes"),
    }


def save_compression_summary(results: dict, output_dir: Path) -> Path:
    """Write CSV plus PNG/PDF; each line represents one compression configuration."""
    rows = [
        {"weight_bits": row["bit_width"], "activation_bits": row["activation_bit_width"],
         "per_channel": row["per_channel"], **experiment_metrics(row)}
        for row in results["experiments"]
    ]
    if not rows:
        raise ValueError("Cannot plot an empty compression comparison.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "compression_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    dimensions = ["weight_bits", "activation_bits", "model_compression_ratio",
                  "activation_boundary_ratio", "test_accuracy"]
    dimensions = [key for key in dimensions if all(row[key] is not None for row in rows)]
    labels = {"weight_bits": "Weight bits", "activation_bits": "Activation bits",
              "model_compression_ratio": "Model storage\nratio",
              "activation_boundary_ratio": "Activation boundary\nratio (not peak)",
              "test_accuracy": "Test accuracy (%)"}
    values = np.array([[row[key] for key in dimensions] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Parallel-coordinates metrics must be finite.")
    low, high = values.min(axis=0), values.max(axis=0)
    padding = np.where(high > low, (high - low) * 0.05, 0.5)
    low, high = low - padding, high + padding
    normalized = (values - low) / (high - low)
    fig, host = plt.subplots(figsize=(12, 5))
    fig.subplots_adjust(left=0.05, right=0.83, bottom=0.20, top=0.90)
    host.set_xlim(0, len(dimensions) - 1)
    host.set_ylim(0, 1)
    host.set_xticks(range(len(dimensions)), [labels[key] for key in dimensions])
    host.set_yticks([])
    for spine in host.spines.values():
        spine.set_visible(False)
    color_scale = plt.Normalize(0, 100)
    for index, row in enumerate(rows):
        host.plot(range(len(dimensions)), normalized[index], alpha=0.85, linewidth=2,
                  color=plt.get_cmap("viridis")(color_scale(row["test_accuracy"])))
    for index, key in enumerate(dimensions):
        axis = host.twinx()
        axis.set_ylim(low[index], high[index])
        axis.spines["right"].set_position(("axes", index / (len(dimensions) - 1)))
        for side in ("left", "top", "bottom"):
            axis.spines[side].set_visible(False)
        axis.tick_params(axis="y", labelsize=8)
    color_axis = fig.add_axes((0.91, 0.24, 0.015, 0.60))
    fig.colorbar(plt.cm.ScalarMappable(norm=color_scale, cmap="viridis"),
                 cax=color_axis, label="Test accuracy (%)")
    samples = results["baseline"]["test_samples"]
    host.set_title(f"Compression: {len(rows)} configurations, {samples:,} test images each")
    path = output_dir / "compression_parallel_coordinates.png"
    try:
        fig.savefig(path, dpi=200, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    finally:
        plt.close(fig)
    return path
