import argparse
import csv
import json
from pathlib import Path

import yaml
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import (
    BDD100KDetectionDataset,
    detection_collate_fn,
)
from evaluate import (
    evaluate_detector,
    print_evaluation_results,
)
from model import build_model
from experiment_checks import canonical_config, check_run, result_directory


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "bdd100k"
)

# Use the held-out night subset of the official validation partition as the final test.
FINAL_TEST_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "official_val_night_FINAL_TEST.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "final_test"
)

# Compare the four checkpoints previously selected by nighttime development mAP.
EXPERIMENTS = {
    "baseline_daytime": (
        PROJECT_ROOT
        / "outputs"
        / "experiments"
        / "baseline_daytime"
        / "best_night_map.pth"
    ),
    "simple_lowlight": (
        PROJECT_ROOT
        / "outputs"
        / "experiments"
        / "simple_lowlight"
        / "best_night_map.pth"
    ),
    "realistic_lowlight": (
        PROJECT_ROOT
        / "outputs"
        / "experiments"
        / "realistic_lowlight"
        / "best_night_map.pth"
    ),
    "real_day_night": (
        PROJECT_ROOT
        / "outputs"
        / "experiments"
        / "real_day_night"
        / "best_night_map.pth"
    ),
}

BATCH_SIZE = 4
NUM_WORKERS = 2
# Keep low-confidence predictions for precision-recall ranking.
SCORE_THRESHOLD = 0.001


# Use the same unaugmented images in the same order for every selected model.
def build_final_test_loader():
    dataset = BDD100KDetectionDataset(
        manifest_path=FINAL_TEST_MANIFEST,
        data_root=DATA_ROOT,
        transform=None,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    return dataset, loader


def load_selected_model(
    checkpoint_path,
    device,
    expected_name,
):
    # Load the trained weights and saved configuration from the selected checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    with (checkpoint_path.parent / "history.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        history = list(csv.DictReader(handle))
    check_run(checkpoint, history, expected_name, selected=True)
    stem = "baseline" if expected_name == "baseline_daytime" else expected_name
    config_path = PROJECT_ROOT / "configs" / f"{stem}.yaml"
    current = canonical_config(yaml.safe_load(config_path.read_text(encoding="utf-8-sig")))
    if canonical_config(checkpoint["config"]) != current:
        raise ValueError(f"Selected checkpoint does not match {config_path}")
    if len(history) != int(current["training"]["epochs"]):
        raise ValueError("The training history does not cover the configured schedule.")
    if float(current["evaluation"]["score_threshold"]) != SCORE_THRESHOLD:
        raise ValueError("Development and final score thresholds differ.")

    config = checkpoint.get(
        "config",
        {},
    )

    model_config = config.get(
        "model",
        {},
    )

    # Reconstruct the detector using the saved class and size settings.
    model = build_model(
        architecture=model_config.get("architecture", "resnet50_fpn"),
        num_classes=int(
            model_config.get(
                "num_classes",
                11,
            )
        ),
        min_size=int(
            model_config.get(
                "min_size",
                640,
            )
        ),
        max_size=int(
            model_config.get(
                "max_size",
                1024,
            )
        ),
    )

    # Restore the trained detector weights before inference.
    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.roi_heads.score_thresh = (
        SCORE_THRESHOLD
    )

    model.to(device)

    model.eval()

    selected_epoch = int(
        checkpoint.get(
            "epoch",
            -1,
        )
    )

    best_dev_map = float(
        checkpoint.get(
            "best_night_map",
            float("nan"),
        )
    )

    return (
        model,
        selected_epoch,
        best_dev_map,
    )


def save_json(
    data,
    path,
):
    with open(
        path,
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    # The main final-evaluation script requires a CUDA-capable GPU.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    device = torch.device(
        "cuda"
    )

    output_dir = result_directory(args.output_dir, EXPERIMENTS)

    dataset, loader = (
        build_final_test_loader()
    )

    print("=" * 70)
    print("FINAL NIGHT TEST EVALUATION")
    print("=" * 70)

    print()
    print(
        f"Final test images: "
        f"{len(dataset):,}"
    )

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

    summary_rows = []

    for (
        experiment_name,
        checkpoint_path,
    ) in EXPERIMENTS.items():

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{checkpoint_path}"
            )

        print()
        print("=" * 70)
        print(
            f"MODEL: "
            f"{experiment_name}"
        )
        print("=" * 70)

        (
            model,
            selected_epoch,
            best_dev_map,
        ) = load_selected_model(
            checkpoint_path,
            device,
            expected_name=experiment_name,
        )

        print(
            f"Selected epoch: "
            f"{selected_epoch}"
        )

        print(
            f"Selected Night Dev mAP: "
            f"{best_dev_map * 100:.2f}%"
        )

        results = evaluate_detector(
            model=model,
            data_loader=loader,
            device=device,
            domain_name=(
                f"Final Night Test - "
                f"{experiment_name}"
            ),
        )

        if results["num_images"] != 3929 or not 0 <= results["map"] <= 1:
            raise ValueError("Unexpected final split size or mAP.")
        print_evaluation_results(
            results
        )

        result_path = (
            output_dir
            / f"{experiment_name}.json"
        )

        # Save the validated checkpoint metrics under the requested run directory.
        save_json(
            {
                "experiment": (
                    experiment_name
                ),
                "selected_epoch": (
                    selected_epoch
                ),
                "night_dev_map": (
                    best_dev_map
                ),
                "final_test": results,
            },
            result_path,
        )

        summary_rows.append(
            {
                "experiment": (
                    experiment_name
                ),
                "selected_epoch": (
                    selected_epoch
                ),
                "night_dev_map": (
                    best_dev_map
                ),
                "final_night_map": (
                    results["map"]
                ),
                "final_night_ap50": (
                    results["map_50"]
                ),
                "final_night_ap75": (
                    results["map_75"]
                ),
                "final_night_ar100": (
                    results["mar_100"]
                ),
                "images_per_second": (
                    results[
                        "images_per_second"
                    ]
                ),
            }
        )

        del model
        torch.cuda.empty_cache()

    # Collect the four final-test results into one comparison table.
    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        output_dir
        / "final_test_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    print()
    print("=" * 70)
    print("FINAL TEST SUMMARY")
    print("=" * 70)

    display_summary = (
        summary.copy()
    )

    for column in [
        "night_dev_map",
        "final_night_map",
        "final_night_ap50",
        "final_night_ap75",
        "final_night_ar100",
    ]:
        # Convert fractional metric values to percentages for console display.
        display_summary[
            column
        ] *= 100.0

    print()
    print(
        display_summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Summary saved to:"
    )

    print(
        summary_path
    )


if __name__ == "__main__":
    main()
