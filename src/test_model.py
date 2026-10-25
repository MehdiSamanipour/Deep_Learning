from pathlib import Path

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


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this test."
        )

    device = torch.device("cuda")

    print("=" * 70)
    print("FASTER R-CNN GPU SANITY CHECK")
    print("=" * 70)

    print()
    print(f"Device: {device}")
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    dataset = BDD100KDetectionDataset(
        manifest_path=MANIFEST_PATH,
        data_root=DATA_ROOT,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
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

    print()
    print("Building Faster R-CNN...")

    model = build_model()
    model.to(device)
    model.train()

    print("Model loaded.")

    torch.cuda.reset_peak_memory_stats()

    print()
    print("Running one training forward pass...")

    loss_dict = model(
        images,
        targets,
    )

    total_loss = sum(
        loss
        for loss in loss_dict.values()
    )

    print()
    print("Loss components:")

    for name, loss in loss_dict.items():
        print(
            f"  {name:25s}: "
            f"{loss.item():.6f}"
        )

    print()
    print(
        f"Total loss: "
        f"{total_loss.item():.6f}"
    )

    all_finite = all(
        torch.isfinite(loss).item()
        for loss in loss_dict.values()
    )

    peak_memory_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    print()
    print(
        f"Peak allocated GPU memory: "
        f"{peak_memory_gb:.2f} GB"
    )

    print(
        f"All losses finite: "
        f"{all_finite}"
    )

    if not all_finite:
        raise RuntimeError(
            "Non-finite loss detected."
        )

    print()
    print("=" * 70)
    print("MODEL SANITY CHECK PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
