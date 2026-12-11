"""Check the submitted manifests and recorded results without loading a model.

This audit uses only Python's standard library. It does not need the BDD100K
images, original annotation JSON files, CUDA or checkpoint binaries. Therefore
it checks recorded-file consistency, not a fresh training or inference run.
Run from the project root: python src/audit_submission.py
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = (
    "baseline_daytime",
    "simple_lowlight",
    "realistic_lowlight",
    "real_day_night",
)
REPORTED_COUNTS = {
    "daytime_train": (33120, 658455),
    "real_day_night_train": (33120, 599957),
}
REPORTED_EPOCHS = {
    "baseline_daytime": 1,
    "simple_lowlight": 5,
    "realistic_lowlight": 3,
    "real_day_night": 4,
}
SEPARATE_SPLITS = (
    ("daytime_train", "daytime_dev"),
    ("night_train", "night_dev"),
    ("real_day_night_train", "daytime_dev"),
    ("real_day_night_train", "night_dev"),
    ("daytime_train", "official_val_night_FINAL_TEST"),
    ("night_train", "official_val_night_FINAL_TEST"),
    ("real_day_night_train", "official_val_night_FINAL_TEST"),
    ("daytime_dev", "official_val_night_FINAL_TEST"),
    ("night_dev", "official_val_night_FINAL_TEST"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(first, second):
    return math.isclose(float(first), float(second), rel_tol=1e-7, abs_tol=1e-8)


def audit_manifests():
    """Count raw manifest entries, keeping them distinct from loader targets."""
    records, identities, rows_by_name = {}, {}, {}
    for path in sorted((ROOT / "outputs" / "metrics").glob("*.csv")):
        rows = read_csv(path)
        require(bool(rows), f"Empty manifest: {path.name}")
        keys = [(row["split"], row["name"]) for row in rows]
        require(len(set(keys)) == len(keys), f"Duplicate image identifiers: {path.name}")
        counts = [int(row["num_objects"]) for row in rows]
        require(all(count >= 0 for count in counts), f"Negative object count: {path.name}")
        total = sum(counts)
        records[path.stem] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256(path),
            "images": len(rows),
            "manifest_box2d_annotations": total,
            "mean_annotations_per_image": total / len(rows),
            "timeofday": dict(sorted(Counter(row["timeofday"] for row in rows).items())),
            "duplicate_image_identifiers": len(keys) - len(set(keys)),
        }
        identities[path.stem] = set(keys)
        rows_by_name[path.stem] = rows

    for name, (images, annotations) in REPORTED_COUNTS.items():
        require(records[name]["images"] == images, f"Reported image count changed: {name}")
        require(records[name]["manifest_box2d_annotations"] == annotations,
                f"Reported annotation count changed: {name}")

    overlaps = []
    for first, second in SEPARATE_SPLITS:
        count = len(identities[first] & identities[second])
        require(count == 0, f"Image identifier overlap: {first} / {second}")
        overlaps.append({"first": first, "second": second, "shared_identifiers": count})

    mixed = records["real_day_night_train"]
    require(mixed["timeofday"] == {"daytime": 16560, "night": 16560},
            "The mixed training manifest is not the reported 50/50 image split")
    for row in rows_by_name["real_day_night_train"]:
        pool = "daytime_train" if row["timeofday"] == "daytime" else "night_train"
        require((row["split"], row["name"]) in identities[pool],
                "A mixed-training image is not in its recorded training pool")

    day_total = records["daytime_train"]["manifest_box2d_annotations"]
    mixed_total = mixed["manifest_box2d_annotations"]
    comparison = {
        "daytime_annotations": day_total,
        "mixed_annotations": mixed_total,
        "mixed_minus_daytime_annotations": mixed_total - day_total,
        "mixed_fewer_percent_relative_to_daytime": 100 * (day_total - mixed_total) / day_total,
        "count_definition": "Manifest num_objects counts objects with box2d before dataset-loader filtering.",
        "valid_training_target_totals": "Not established without the raw JSON annotations and image dimensions.",
    }
    return records, overlaps, comparison


def audit_results():
    """Recheck checkpoint selection and table values against saved files."""
    summary_path = ROOT / "outputs" / "final_test" / "final_test_summary.csv"
    summary_rows = read_csv(summary_path)
    summary = {row["experiment"]: row for row in summary_rows}
    require(len(summary_rows) == len(EXPERIMENTS) and set(summary) == set(EXPERIMENTS),
            "Final summary does not contain exactly the four reported experiments")
    records = {}
    for name in EXPERIMENTS:
        history_path = ROOT / "outputs" / "experiments" / name / "history.csv"
        final_path = ROOT / "outputs" / "final_test" / f"{name}.json"
        history = sorted(read_csv(history_path), key=lambda row: int(row["epoch"]))
        require([int(row["epoch"]) for row in history] == list(range(1, 6)),
                f"Expected five recorded epochs: {name}")
        # max() keeps the first epoch in a tie, matching the trainer's > comparison.
        best = max(history, key=lambda row: float(row["night_dev_map"]))
        final = read_json(final_path)
        row = summary[name]
        require(final["experiment"] == name, f"Experiment-name mismatch: {name}")
        require(int(best["epoch"]) == int(final["selected_epoch"]) == int(row["selected_epoch"]),
                f"Checkpoint selection differs from the night-development maximum: {name}")
        require(int(best["epoch"]) == REPORTED_EPOCHS[name],
                f"Selected epoch differs from the final report: {name}")
        require(close(best["night_dev_map"], final["night_dev_map"])
                and close(best["night_dev_map"], row["night_dev_map"]),
                f"Night-development mAP mismatch: {name}")
        metrics = final["final_test"]
        require(int(metrics["num_images"]) == 3929, f"Wrong final-night image count: {name}")
        for json_key, csv_key in (
            ("map", "final_night_map"),
            ("map_50", "final_night_ap50"),
            ("map_75", "final_night_ap75"),
            ("mar_100", "final_night_ar100"),
        ):
            require(close(metrics[json_key], row[csv_key]), f"Final metric mismatch: {name}/{json_key}")
        require(read_json(ROOT / "results" / "final_test" / f"{name}.json") == final,
                f"Mirrored final result differs: {name}")
        require(read_csv(ROOT / "results" / "training_history" / f"{name}_history.csv") == history,
                f"Mirrored training history differs: {name}")
        records[name] = {
            "selected_epoch": int(best["epoch"]),
            "selection_metric": "night-development mAP at IoU 0.50:0.95",
            "night_dev_map_50_95": float(best["night_dev_map"]),
            "final_night_map_50_95": metrics["map"],
            "final_night_map_50": metrics["map_50"],
            "final_night_images": metrics["num_images"],
            "history_sha256": sha256(history_path),
            "final_json_sha256": sha256(final_path),
        }
    require(read_csv(ROOT / "results" / "final_test" / "final_test_summary.csv") == summary_rows,
            "Mirrored final summary differs")
    return records


def check_checkpoint_files(manifest):
    """Optionally check actual LFS objects; a pointer is never a usable model."""
    checked = []
    for entry in manifest["selected_checkpoints"]:
        path = ROOT / entry["path"]
        require(path.is_file(), f"Checkpoint is missing: {entry['path']}")
        require(path.stat().st_size == entry["size_bytes"],
                f"Checkpoint size differs, or only an LFS pointer is present: {entry['path']}")
        actual = sha256(path)
        require(actual == entry["sha256"], f"Checkpoint SHA-256 mismatch: {entry['path']}")
        checked.append({"path": entry["path"], "sha256": actual, "status": "verified"})
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs" / "reproducibility" / "submission_audit.json")
    parser.add_argument("--check-checkpoints", action="store_true",
                        help="Also hash the four selected checkpoint binaries; they must be downloaded first.")
    args = parser.parse_args()
    manifests, overlaps, annotation_comparison = audit_manifests()
    results = audit_results()
    checkpoint_manifest = read_json(ROOT / "docs" / "reproducibility" / "checkpoint_manifest.json")
    checkpoints = check_checkpoint_files(checkpoint_manifest) if args.check_checkpoints else "not_requested"
    report = {
        "schema_version": 1,
        "status": "passed",
        "scope": "Recorded manifest/result consistency only; no model training or inference.",
        "annotation_comparison": annotation_comparison,
        "manifests": manifests,
        "image_identifier_overlap_checks": overlaps,
        "experiments": results,
        "checkpoint_binary_verification": checkpoints,
        "limitations": [
            "Manifest counts are before class filtering, clipping and invalid-box rejection.",
            "No raw-image or raw-annotation content was audited.",
            "No shared image identifiers does not establish independence of scene content.",
            "Consistency of saved metrics does not independently reproduce model predictions.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Recorded-file audit passed.")
    print("Daytime: 33,120 images; 658,455 manifest-level bounding-box annotations.")
    print("Mixed:   33,120 images; 599,957 manifest-level bounding-box annotations.")
    print("Mixed has 58,498 fewer annotations (8.88% relative to daytime).")
    print("Selected epochs: A=1, B=5, C=3, D=4; final metrics match the saved records.")
    print("No model training or inference was performed.")
    print(f"Audit JSON: {args.output}")


if __name__ == "__main__":
    main()
