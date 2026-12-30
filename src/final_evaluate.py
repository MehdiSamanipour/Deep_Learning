"""Slides 9 and 10. Evaluate the four selected models on the held-out night frames."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from audit_submission import check_checkpoint_files, read_json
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
    check_run,
    check_split,
    result_directory,
    with_run_root,
)
from model import build_model
from study import CONFIG_FILES, RUN_LABELS, RUN_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data" / "bdd100k"

# Use the held-out night subset of the official validation partition as the final test.
FINAL_TEST_MANIFEST = PROJECT_ROOT / "outputs" / "metrics" / "official_val_night_FINAL_TEST.csv"

# A fresh evaluation must leave the recorded final results intact.
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reevaluation" / "run_01"


def selected_paths(run_root=None):
    base = PROJECT_ROOT / (run_root if run_root is not None else "outputs/experiments")
    return {name: base / name / "best_night_map.pth" for name in RUN_NAMES.values()}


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

    check_split(dataset.samples, "val", {"night": 3929})
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=detection_collate_fn,
        persistent_workers=(NUM_WORKERS > 0),
    )

    return dataset, loader


def load_selected_model(
    checkpoint_path,
    device,
    expected_name,
    run_root=None,
):
    # Load the trained weights and saved configuration from the selected checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # Published histories follow the paths in report reference [3]. New runs
    # keep their own history beside their weights.
    history_path = (
        PROJECT_ROOT / "results" / "training_history" / f"{expected_name}_history.csv"
        if run_root is None
        else checkpoint_path.parent / "history.csv"
    )
    with history_path.open(encoding="utf-8-sig", newline="") as handle:
        history = list(csv.DictReader(handle))
    check_run(checkpoint, history, expected_name, selected=True)
    config_path = PROJECT_ROOT / "configs" / CONFIG_FILES[expected_name]
    current = canonical_config(yaml.safe_load(config_path.read_text(encoding="utf-8-sig")))
    current = with_run_root(current, run_root)
    if canonical_config(checkpoint["config"]) != current:
        raise ValueError(f"Selected checkpoint does not match {config_path}")
    if len(history) != int(current["training"]["epochs"]):
        raise ValueError("The training history does not cover the configured schedule.")
    if float(current["evaluation"]["score_threshold"]) != SCORE_THRESHOLD:
        raise ValueError("Development and final score thresholds differ.")

    # The validated YAML and the saved architecture agree.
    model = build_model(**current["model"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.roi_heads.score_thresh = SCORE_THRESHOLD
    model.to(device)
    model.eval()
    return model, int(checkpoint["epoch"]), float(checkpoint["best_night_map"])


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", type=Path, help="Use the same A-D parent directory as train.py."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    # The main final-evaluation script requires a CUDA-capable GPU.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    device = torch.device("cuda")

    experiments = selected_paths(args.run_root)
    if args.run_root is None:
        check_checkpoint_files(
            read_json(PROJECT_ROOT / "docs/reproducibility/checkpoint_manifest.json")
        )
    output_dir = result_directory(args.output_dir, experiments)

    dataset, loader = build_final_test_loader()

    print("=" * 70)
    print("FINAL NIGHT EVALUATION ON THE OFFICIAL VALIDATION SPLIT")
    print("=" * 70)

    print()
    print(f"Final test images: {len(dataset):,}")

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    summary_rows = []

    for (
        experiment_name,
        checkpoint_path,
    ) in experiments.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print()
        print("=" * 70)
        print(f"MODEL: {RUN_LABELS[experiment_name]}")
        print("=" * 70)

        (
            model,
            selected_epoch,
            best_dev_map,
        ) = load_selected_model(
            checkpoint_path,
            device,
            expected_name=experiment_name,
            run_root=args.run_root,
        )

        print(f"Selected epoch: {selected_epoch}")

        print(f"Selected Night Dev mAP: {best_dev_map * 100:.2f}%")

        results = evaluate_detector(
            model=model,
            data_loader=loader,
            device=device,
            domain_name=(f"Final Night Test - {experiment_name}"),
        )

        if results["num_images"] != 3929 or not 0 <= results["map"] <= 1:
            raise ValueError("Unexpected final split size or mAP.")
        print_evaluation_results(results)

        result_path = output_dir / f"{experiment_name}.json"

        # Save the validated checkpoint metrics under the requested run directory.
        save_json(
            {
                "experiment": (experiment_name),
                "selected_epoch": (selected_epoch),
                "night_dev_map": (best_dev_map),
                "final_test": results,
            },
            result_path,
        )

        summary_rows.append(
            {
                "experiment": (experiment_name),
                "selected_epoch": (selected_epoch),
                "night_dev_map": (best_dev_map),
                "final_night_map": (results["map"]),
                "final_night_ap50": (results["map_50"]),
                "final_night_ap75": (results["map_75"]),
                "final_night_ar100": (results["mar_100"]),
                "images_per_second": (results["images_per_second"]),
            }
        )

        del model
        torch.cuda.empty_cache()

    # Collect the four final-test results into one comparison table.
    summary = pd.DataFrame(summary_rows)

    summary_path = output_dir / "final_test_summary.csv"

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    print()
    print("=" * 70)
    print("FINAL TEST SUMMARY")
    print("=" * 70)

    display_summary = summary.copy()

    for column in [
        "night_dev_map",
        "final_night_map",
        "final_night_ap50",
        "final_night_ap75",
        "final_night_ar100",
    ]:
        # Convert fractional metric values to percentages for console display.
        display_summary[column] *= 100.0

    print()
    print(display_summary.to_string(index=False))

    print()
    print("Summary saved to:")

    print(summary_path)


if __name__ == "__main__":
    main()
