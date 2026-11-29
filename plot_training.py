"""Plot baseline loss and accuracy histories without retraining."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def plot_training(checkpoint_path: Path, output_dir: Path) -> None:
    """Save report-ready curves from a locally generated training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    history = checkpoint["train_history"]
    keys = ("loss", "val_loss", "accuracy", "val_accuracy")
    length = len(history["loss"])
    if length == 0 or any(len(history[key]) != length for key in keys):
        raise ValueError("Loss and accuracy histories must be nonempty and equally long.")
    if any(not math.isfinite(value) for key in keys for value in history[key]):
        raise ValueError("Training history contains non-finite values.")
    if checkpoint["epoch"] + 1 != length:
        raise ValueError("Checkpoint epoch does not match the recorded history length.")

    epochs = range(1, length + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, train_key, val_key, title, ylabel in (
        (axes[0], "loss", "val_loss", "Cross-entropy loss", "Loss"),
        (axes[1], "accuracy", "val_accuracy", "Top-1 accuracy", "Accuracy (%)"),
    ):
        ax.plot(epochs, history[train_key], label="Training")
        ax.plot(epochs, history[val_key], label="Validation")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[1].set_ylim(0, 100)
    fig.suptitle(f"MobileNet-v2 on CIFAR-10 ({length} epochs)")
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for extension in ("png", "pdf"):
            output = output_dir / f"baseline_training_curves.{extension}"
            fig.savefig(output, dpi=200, bbox_inches="tight")
            print(f"Saved {output}")
    finally:
        plt.close(fig)
    print(f"Plotted {length} epochs from {checkpoint_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints") / "latest.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    plot_training(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
