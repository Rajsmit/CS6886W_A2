"""Optional W&B logging of aggregate metrics, never source code or checkpoints."""

from pathlib import Path
from typing import Optional

from src.evaluation.compression_results import experiment_metrics


def log_wandb_experiment(
    result: dict, project: str, entity: Optional[str], group: str,
    directory: Path, mode: str, chart_path: Optional[Path] = None,
) -> dict:
    import wandb

    if mode not in ("offline", "online"):
        raise ValueError("W&B mode must be offline or online.")
    directory.mkdir(parents=True, exist_ok=True)
    config = result["compression_stats"]["config"]
    with wandb.init(
        project=project, entity=entity, group=group, mode=mode, dir=str(directory),
        name=f"W{result['bit_width']}-A{result['activation_bit_width'] or 'off'}",
        job_type="compression-evaluation", tags=["question-3"],
        config={"weight_bits": result["bit_width"],
                "activation_bits": result["activation_bit_width"],
                "per_channel": result["per_channel"],
                "weight_symmetric": config["symmetric"],
                "activation_symmetric": config["activation_symmetric"],
                "seed": result["seed"], "dataset": "CIFAR-10"},
        save_code=False,
        settings=wandb.Settings(disable_git=True, disable_code=True, x_disable_stats=True),
    ) as run:
        metrics = {key: value for key, value in experiment_metrics(result).items() if value is not None}
        run.log(metrics)
        if chart_path is not None:
            run.log({"parallel_coordinates_preview": wandb.Image(str(chart_path))})
        info = {"id": run.id, "directory": run.dir, "mode": mode,
                "url": run.url if mode == "online" else None}
    return info
