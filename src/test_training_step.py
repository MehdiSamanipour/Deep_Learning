from pathlib import Path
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

BATCH_SIZE = 2
LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    device = torch.device("cuda")

    print("=" * 70)
    print("FASTER R-CNN TRAINING STEP TEST")
    print("=" * 70)

    print()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {BATCH_SIZE}")

    dataset = BDD100KDetectionDataset(
        manifest_path=MANIFEST_PATH,
        data_root=DATA_ROOT,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate_fn,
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

    images, targets = next(iter(loader))

    images = [
        image.to(device)
        for image in images
    ]

    targets = [
        {
            key: value.to(device)
            for key, value in target.items()
        }
        for target in targets
    ]

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    start_time = time.perf_counter()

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

    print()
    print("Forward losses:")

    for name, loss in loss_dict.items():
        print(
            f"  {name:25s}: "
            f"{loss.item():.6f}"
        )

    print(
        f"  {'total_loss':25s}: "
        f"{total_loss.item():.6f}"
    )

    scaler.scale(
        total_loss
    ).backward()

    scaler.step(
        optimizer
    )

    scaler.update()

    torch.cuda.synchronize()

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / (1024 ** 3)
    )

    all_finite = all(
        torch.isfinite(loss).item()
        for loss in loss_dict.values()
    )

    print()
    print("Training step:")
    print(
        f"  Time:              "
        f"{elapsed_time:.2f} s"
    )
    print(
        f"  Peak allocated:    "
        f"{peak_allocated:.2f} GB"
    )
    print(
        f"  Peak reserved:     "
        f"{peak_reserved:.2f} GB"
    )
    print(
        f"  All losses finite: "
        f"{all_finite}"
    )

    if not all_finite:
        raise RuntimeError(
            "Non-finite loss detected."
        )

    print()
    print("=" * 70)
    print("TRAINING STEP TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
