import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from dataset import (
    BDD100KDetectionDataset,
    detection_collate_fn,
)
from evaluate import (
    evaluate_detector,
    print_evaluation_results,
)
from model import build_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "bdd100k"
)

DAYTIME_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "daytime_dev.csv"
)

NIGHT_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "night_dev.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "evaluation_sanity_check.json"
)

NUM_IMAGES_PER_DOMAIN = 100

BATCH_SIZE = 2
NUM_WORKERS = 2


def create_loader(manifest_path):
    dataset = BDD100KDetectionDataset(
        manifest_path=manifest_path,
        data_root=DATA_ROOT,
    )

    num_samples = min(
        NUM_IMAGES_PER_DOMAIN,
        len(dataset),
    )

    subset = Subset(
        dataset,
        range(num_samples),
    )

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    return loader


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    device = torch.device("cuda")

    print("=" * 70)
    print("COCO-STYLE EVALUATION SANITY CHECK")
    print("=" * 70)

    print()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    print(
        f"Images per domain: "
        f"{NUM_IMAGES_PER_DOMAIN}"
    )

    print()
    print(
        "Important: the BDD100K prediction head "
        "is still randomly initialized."
    )

    print(
        "These metrics are only an evaluation "
        "pipeline sanity check."
    )

    model = build_model()

    model.roi_heads.score_thresh = 0.001

    model.to(device)

    daytime_loader = create_loader(
        DAYTIME_MANIFEST
    )

    night_loader = create_loader(
        NIGHT_MANIFEST
    )

    daytime_results = evaluate_detector(
        model=model,
        data_loader=daytime_loader,
        device=device,
        domain_name="Daytime Dev Sanity",
    )

    print_evaluation_results(
        daytime_results
    )

    night_results = evaluate_detector(
        model=model,
        data_loader=night_loader,
        device=device,
        domain_name="Night Dev Sanity",
    )

    print_evaluation_results(
        night_results
    )

    output = {
        "warning": (
            "Sanity-check metrics from an "
            "untrained BDD100K prediction head. "
            "Do not use as experimental results."
        ),
        "daytime": daytime_results,
        "night": night_results,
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
            output,
            file,
            indent=4,
        )

    print()
    print("=" * 70)
    print("EVALUATION PIPELINE TEST PASSED")
    print("=" * 70)

    print()
    print(
        f"Saved sanity-check metrics to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
