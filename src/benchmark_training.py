from pathlib import Path
import json
import time

import torch
from torch.utils.data import DataLoader

from dataset import (
    BDD100KDetectionDataset,
    detection_collate_fn,
)
from model import build_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data" / "bdd100k"

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "daytime_train.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "hardware_benchmark.json"
)

BATCH_SIZE = 4

NUM_WARMUP_STEPS = 3
NUM_BENCHMARK_STEPS = 20

LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005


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


def run_training_step(
    model,
    optimizer,
    scaler,
    images,
    targets,
    device,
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

    optimizer.zero_grad(
        set_to_none=True
    )

    with torch.amp.autocast(
        device_type="cuda",
        dtype=torch.float16,
    ):
        loss_dict = model(
            images,
            targets,
        )

        total_loss = sum(
            loss
            for loss in loss_dict.values()
        )

    scaler.scale(
        total_loss
    ).backward()

    scaler.step(
        optimizer
    )

    scaler.update()

    return total_loss.detach()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this benchmark."
        )

    device = torch.device("cuda")

    print("=" * 70)
    print("Faster R-CNN Training Benchmark")
    print("=" * 70)

    print()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )
    print(
        f"Batch size: {BATCH_SIZE}"
    )
    print(
        f"Benchmark steps: {NUM_BENCHMARK_STEPS}"
    )

    dataset = BDD100KDetectionDataset(
        manifest_path=MANIFEST_PATH,
        data_root=DATA_ROOT,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        persistent_workers=True,
    )

    model = build_model()
    model.to(device)
    model.train()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
    )

    iterator = iter(loader)

    print()
    print("Warm-up...")

    for _ in range(NUM_WARMUP_STEPS):
        images, targets = next(iterator)

        run_training_step(
            model,
            optimizer,
            scaler,
            images,
            targets,
            device,
        )

    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    losses = []
    step_times = []

    print()
    print("Benchmarking...")

    for step in range(
        1,
        NUM_BENCHMARK_STEPS + 1,
    ):
        images, targets = next(iterator)

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        loss = run_training_step(
            model,
            optimizer,
            scaler,
            images,
            targets,
            device,
        )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start_time
        )

        loss_value = loss.item()

        losses.append(loss_value)
        step_times.append(elapsed)

        print(
            f"Step {step:02d}/"
            f"{NUM_BENCHMARK_STEPS} | "
            f"Loss: {loss_value:.4f} | "
            f"Time: {elapsed:.3f} s"
        )

    average_step_time = (
        sum(step_times)
        / len(step_times)
    )

    average_loss = (
        sum(losses)
        / len(losses)
    )

    images_per_second = (
        BATCH_SIZE
        / average_step_time
    )

    peak_allocated_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    peak_reserved_gb = (
        torch.cuda.max_memory_reserved()
        / (1024 ** 3)
    )

    full_epoch_steps = (
        len(dataset)
        + BATCH_SIZE
        - 1
    ) // BATCH_SIZE

    estimated_epoch_seconds = (
        full_epoch_steps
        * average_step_time
    )

    estimated_epoch_hours = (
        estimated_epoch_seconds
        / 3600
    )

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "warmup_steps": NUM_WARMUP_STEPS,
        "benchmark_steps": NUM_BENCHMARK_STEPS,
        "average_loss": average_loss,
        "average_step_time_seconds": average_step_time,
        "images_per_second": images_per_second,
        "peak_allocated_gb": peak_allocated_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "full_training_samples": len(dataset),
        "estimated_full_epoch_hours": estimated_epoch_hours,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    print()
    print("=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)

    print()
    print(
        f"Average loss:          "
        f"{average_loss:.4f}"
    )

    print(
        f"Average step time:     "
        f"{average_step_time:.3f} s"
    )

    print(
        f"Images per second:     "
        f"{images_per_second:.2f}"
    )

    print(
        f"Peak allocated VRAM:   "
        f"{peak_allocated_gb:.2f} GB"
    )

    print(
        f"Peak reserved VRAM:    "
        f"{peak_reserved_gb:.2f} GB"
    )

    print(
        f"Estimated full epoch:  "
        f"{estimated_epoch_hours:.2f} hours"
    )

    print()
    print(
        f"Saved benchmark to: "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
