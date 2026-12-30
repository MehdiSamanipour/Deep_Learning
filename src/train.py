"""Slides 4 and 8. Fine-tune the detector and rank epochs by night development mAP."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from augmentations import build_training_transform
from dataset import (
    BDD100KDetectionDataset,
    detection_collate_fn,
)
from evaluate import (
    evaluate_detector,
    print_evaluation_results,
)
from experiment_checks import (
    canonical_config,
    check_resume,
    check_run,
    check_split,
    with_run_root,
)
from model import build_model
from study import RUN_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Resolve relative paths from the project root.
def resolve_path(path_value):
    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# Read the experiment settings from the YAML configuration.
def load_config(config_path):
    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:
        return canonical_config(yaml.safe_load(file))


# Set random seeds for initialization, data ordering and augmentation.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Build a seeded loader with a collate function for variable object counts.
def create_loader(
    manifest_path,
    data_root,
    batch_size,
    num_workers,
    shuffle,
    seed,
    transform=None,
):
    dataset = BDD100KDetectionDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        transform=transform,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        persistent_workers=(num_workers > 0),
        generator=generator,
    )

    return dataset, loader


# Move every target tensor to the same device as the model.
def move_targets_to_device(targets, device):
    return [
        {
            key: value.to(
                device,
                non_blocking=True,
            )
            for key, value in target.items()
        }
        for target in targets
    ]


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scaler,
    device,
    epoch,
    log_every,
    amp_enabled,
    max_steps=None,
):
    # Enable training behaviour at the start of the epoch.
    model.train()

    running_losses = {}
    total_steps = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    for step, (images, targets) in enumerate(
        data_loader,
        start=1,
    ):
        images = [
            image.to(
                device,
                non_blocking=True,
            )
            for image in images
        ]

        targets = move_targets_to_device(
            targets,
            device,
        )

        # Clear gradients from the previous batch.
        optimizer.zero_grad(set_to_none=True)

        # Use mixed precision during the forward pass when AMP is enabled.
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            loss_dict = model(
                images,
                targets,
            )

            # Sum the RPN and detection-head classification and box-regression losses.
            total_loss = sum(loss for loss in loss_dict.values())

        # Stop if the loss is NaN or infinite instead of continuing an invalid run.
        if not torch.isfinite(total_loss).item():
            raise RuntimeError(f"Non-finite loss detected: {total_loss.item()}")

        # Backpropagate the scaled loss; the scaler handles the optimizer update below.
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        current_losses = {name: loss.detach().item() for name, loss in loss_dict.items()}
        current_losses["total_loss"] = total_loss.detach().item()

        for name, value in current_losses.items():
            running_losses[name] = running_losses.get(name, 0.0) + value

        total_steps += 1

        if step == 1 or step % log_every == 0:
            print(
                f"Epoch {epoch} | "
                f"Step {step:,}/{len(data_loader):,} | "
                f"Loss: {total_loss.item():.4f}"
            )

        # Stop after the requested number of batches during a smoke test.
        if max_steps is not None and total_steps >= max_steps:
            break

    # Wait for queued GPU operations before reporting the epoch duration.
    torch.cuda.synchronize()

    elapsed_seconds = time.perf_counter() - start_time

    average_losses = {name: value / total_steps for name, value in running_losses.items()}

    peak_allocated_gb = torch.cuda.max_memory_allocated() / (1024**3)

    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)

    average_losses["training_seconds"] = elapsed_seconds
    average_losses["peak_allocated_gb"] = peak_allocated_gb
    average_losses["peak_reserved_gb"] = peak_reserved_gb
    average_losses["steps"] = total_steps

    return average_losses


# Save weights, optimizer/scaler states and metadata for evaluation or resuming.
def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    epoch,
    best_night_map,
    config,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_night_map": best_night_map,
        "config": config,
    }

    # Preserve the previous file if a write is interrupted.
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


# Restore training state; RNG states are not saved, so resuming is not bit-exact.
def load_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    scaler,
    device,
    config,
    history,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    check_resume(checkpoint["config"], config)
    check_run(checkpoint, history, config["experiment"]["name"], selected=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = checkpoint["epoch"] + 1
    best_night_map = checkpoint.get(
        "best_night_map",
        float("-inf"),
    )

    return start_epoch, best_night_map


def save_json(data, path):
    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/reproduction/run_01"),
        help="Parent directory for fresh A-D runs.",
    )

    parser.add_argument(
        "--config",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--resume",
        default=None,
        type=str,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    config_path = resolve_path(args.config)
    # Published checkpoints are read-only inputs. Write new runs separately.
    config = with_run_root(load_config(config_path), args.run_root)

    seed = int(config["seed"])
    set_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    device = torch.device("cuda")

    experiment_name = config["experiment"]["name"]

    data_root = resolve_path(config["data"]["root"])

    train_manifest = resolve_path(config["data"]["train_manifest"])

    daytime_dev_manifest = resolve_path(config["data"]["daytime_dev_manifest"])

    night_dev_manifest = resolve_path(config["data"]["night_dev_manifest"])

    augmentation_name = config["data"].get(
        "augmentation",
        "none",
    )

    training_config = config["training"]
    evaluation_config = config["evaluation"]

    output_dir = resolve_path(config["output"]["directory"])

    if output_dir.resolve().is_relative_to((PROJECT_ROOT / "outputs/experiments").resolve()):
        raise ValueError("The published checkpoints are read-only. Choose a new --run-root.")

    # Keep the diagnostic run separate from the full training experiment.
    if args.smoke_test:
        output_dir = PROJECT_ROOT / "outputs" / "review" / "smoke" / experiment_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Check for an existing history before starting a new full run.
    history_path = output_dir / "history.csv"

    if args.resume is None and not args.smoke_test and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Existing experiment files found at {output_dir}. "
            "Use --resume with last.pth or choose a new output directory."
        )

    # Apply the chosen augmentation to training data; development images stay unchanged.
    train_transform = build_training_transform(augmentation_name)

    print("=" * 70)
    print("BDD100K FASTER R-CNN TRAINING")
    print("=" * 70)

    print()
    print(f"Experiment: {RUN_LABELS.get(experiment_name, experiment_name)}")
    print(f"Augmentation identifier: {augmentation_name}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Output: {output_dir}")

    train_dataset, train_loader = create_loader(
        manifest_path=train_manifest,
        data_root=data_root,
        batch_size=int(training_config["batch_size"]),
        num_workers=int(training_config["num_workers"]),
        shuffle=True,
        seed=seed,
        transform=train_transform,
    )

    day_dev, daytime_dev_loader = create_loader(
        manifest_path=daytime_dev_manifest,
        data_root=data_root,
        batch_size=int(evaluation_config["batch_size"]),
        num_workers=int(evaluation_config["num_workers"]),
        shuffle=False,
        seed=seed,
        transform=None,
    )

    night_dev, night_dev_loader = create_loader(
        manifest_path=night_dev_manifest,
        data_root=data_root,
        batch_size=int(evaluation_config["batch_size"]),
        num_workers=int(evaluation_config["num_workers"]),
        shuffle=False,
        seed=seed,
        transform=None,
    )

    print()
    print(f"Training samples: {len(train_dataset):,}")

    if experiment_name in RUN_LABELS:
        # The two development sets come from the official training partition.
        balance = (
            {"daytime": 16560, "night": 16560}
            if experiment_name == "real_day_night"
            else {"daytime": 33120}
        )
        check_split(train_dataset.samples, "train", balance)
        check_split(day_dev.samples, "train", {"daytime": 3680})
        check_split(night_dev.samples, "train", {"night": 2802})
        names = [set(ds.samples["name"]) for ds in (train_dataset, day_dev, night_dev)]
        if len(set.union(*names)) != sum(map(len, names)):
            raise ValueError("An image appears in more than one training or development split.")

    # Construct the detector using the architecture and image-size settings.
    model = build_model(
        num_classes=int(config["model"]["num_classes"]),
        min_size=int(config["model"]["min_size"]),
        max_size=int(config["model"]["max_size"]),
        architecture=config["model"].get("architecture", "resnet50_fpn"),
    )

    # Retain low-confidence detections for development precision-recall ranking.
    model.roi_heads.score_thresh = float(evaluation_config["score_threshold"])

    model.to(device)

    # Use the same SGD settings across the four main experiments.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        momentum=float(training_config["momentum"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    amp_enabled = bool(training_config["amp"])

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    start_epoch = 1
    best_night_map = float("-inf")

    history = []
    # Resume only when a checkpoint is explicitly supplied.
    if args.resume is not None:
        checkpoint_path = resolve_path(args.resume)

        print()
        print(f"Resuming from: {checkpoint_path}")

        if args.smoke_test:
            raise ValueError("Run a fresh smoke test separately from --resume.")
        if checkpoint_path.resolve() != (output_dir / "last.pth").resolve():
            raise ValueError("Use the last.pth in this run's configured output directory.")
        if not history_path.is_file():
            raise ValueError("Restoring a full run requires its matching history.csv.")
        history = pd.read_csv(history_path).to_dict(orient="records")
        # A previous best may never be beaten after resuming. Verify it first.
        previous_best = torch.load(
            output_dir / "best_night_map.pth", map_location="cpu", weights_only=True
        )
        check_resume(previous_best["config"], config)
        check_run(previous_best, history, experiment_name, selected=True)
        del previous_best
        start_epoch, best_night_map = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scaler,
            device,
            config,
            history,
        )

        print(f"Resume epoch: {start_epoch}")

    total_epochs = int(training_config["epochs"])

    if args.smoke_test:
        total_epochs = 1

    for epoch in range(
        start_epoch,
        total_epochs + 1,
    ):
        print()
        print("=" * 70)
        print(f"EPOCH {epoch}/{total_epochs}")
        print("=" * 70)

        max_steps = 100 if args.smoke_test else None

        train_metrics = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            log_every=int(training_config["log_every"]),
            amp_enabled=amp_enabled,
            max_steps=max_steps,
        )

        print()
        print(f"Average training loss: {train_metrics['total_loss']:.4f}")
        print(f"Training time: {train_metrics['training_seconds'] / 60:.2f} min")
        print(f"Peak allocated VRAM: {train_metrics['peak_allocated_gb']:.2f} GiB")

        if args.smoke_test:
            print()
            print("=" * 70)
            print("SMOKE TEST PASSED")
            print("=" * 70)

            save_checkpoint(
                output_dir / "smoke_test_last.pth",
                model,
                optimizer,
                scaler,
                epoch,
                best_night_map,
                config,
            )
            break

        # Measure daytime generalisation after the epoch.
        daytime_results = evaluate_detector(
            model=model,
            data_loader=daytime_dev_loader,
            device=device,
            domain_name=f"Daytime Dev Epoch {epoch}",
        )

        print_evaluation_results(daytime_results)

        # Use night development data for selection, keeping the final test separate.
        night_results = evaluate_detector(
            model=model,
            data_loader=night_dev_loader,
            device=device,
            domain_name=f"Night Dev Epoch {epoch}",
        )

        print_evaluation_results(night_results)

        epoch_metrics = {
            "epoch": epoch,
            "train_total_loss": train_metrics["total_loss"],
            "train_loss_classifier": train_metrics.get("loss_classifier"),
            "train_loss_box_reg": train_metrics.get("loss_box_reg"),
            "train_loss_objectness": train_metrics.get("loss_objectness"),
            "train_loss_rpn_box_reg": train_metrics.get("loss_rpn_box_reg"),
            "training_seconds": train_metrics["training_seconds"],
            "peak_allocated_gb": train_metrics["peak_allocated_gb"],
            "daytime_dev_map": daytime_results["map"],
            "daytime_dev_ap50": daytime_results["map_50"],
            "night_dev_map": night_results["map"],
            "night_dev_ap50": night_results["map_50"],
        }

        history.append(epoch_metrics)

        # Record the training losses and development metrics for later analysis.
        temporary = history_path.with_suffix(".csv.tmp")
        pd.DataFrame(history).to_csv(temporary, index=False)
        temporary.replace(history_path)

        evaluation_path = output_dir / f"evaluation_epoch_{epoch:02d}.json"

        save_json(
            {
                "epoch": epoch,
                "daytime_dev": daytime_results,
                "night_dev": night_results,
            },
            evaluation_path,
        )

        current_night_map = night_results["map"]

        # Save a new best checkpoint only when nighttime development mAP improves.
        if current_night_map > best_night_map:
            best_night_map = current_night_map

            best_checkpoint = output_dir / "best_night_map.pth"

            save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                scaler,
                epoch,
                best_night_map,
                config,
            )

            print()
            print("New best night-time development mAP.")
            print(f"Best Night Dev mAP: {best_night_map * 100:.2f}%")

        # Also save the latest state so an interrupted experiment can be resumed.
        last_checkpoint = output_dir / "last.pth"

        save_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scaler,
            epoch,
            best_night_map,
            config,
        )

    if not args.smoke_test:
        print()
        print("=" * 70)
        print("TRAINING COMPLETED")
        print("=" * 70)

        print()
        print(f"Best Night Dev mAP: {best_night_map * 100:.2f}%")
        print("Results directory:")
        print(output_dir)


if __name__ == "__main__":
    main()
