"""Check the submitted manifests and the measurements behind slides 3, 4 and 8-11.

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
from itertools import pairwise
from pathlib import Path

from study import FOREGROUND, RUN_NAMES

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = tuple(RUN_NAMES.values())
REPORTED_COUNTS = {
    "daytime_train": (33120, 658455),
    "real_day_night_train": (33120, 599957),
    "official_val_night_FINAL_TEST": (3929, 64973),
}
REPORTED_EPOCHS = {
    "baseline_daytime": 1,
    "simple_lowlight": 5,
    "realistic_lowlight": 3,
    "real_day_night": 4,
}
SEPARATE_SPLITS = (
    ("daytime_train", "night_train"),
    ("daytime_dev", "night_dev"),
    ("daytime_train", "night_dev"),
    ("night_train", "daytime_dev"),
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

    require(
        set(records) == {s for pair in SEPARATE_SPLITS for s in pair},
        "Expected the six image lists used in the presentation.",
    )
    for key, size, split, time in (
        ("daytime_train", 33120, "train", "daytime"),
        ("night_train", 25226, "train", "night"),
        ("real_day_night_train", 33120, "train", None),
        ("daytime_dev", 3680, "train", "daytime"),
        ("night_dev", 2802, "train", "night"),
        ("official_val_night_FINAL_TEST", 3929, "val", "night"),
    ):
        require(records[key]["images"] == size, f"Unexpected image count: {key}")
        require(
            all(
                r["split"] == split and (time is None or r["timeofday"] == time)
                for r in rows_by_name[key]
            ),
            f"Wrong image partition: {key}",
        )
    names = {k: {name for _, name in ids} for k, ids in identities.items()}
    for name, (images, annotations) in REPORTED_COUNTS.items():
        require(records[name]["images"] == images, f"Reported image count changed: {name}")
        require(
            records[name]["manifest_box2d_annotations"] == annotations,
            f"Reported annotation count changed: {name}",
        )

    overlaps = []
    for first, second in SEPARATE_SPLITS:
        count = len(identities[first] & identities[second])
        require(count == 0, f"Image identifier overlap: {first} / {second}")
        # Split prefixes alone cannot detect an image reused under train and val.
        common_names = len(names[first] & names[second])
        require(common_names == 0, f"Shared image name: {first} / {second}")
        overlaps.append(
            {
                "first": first,
                "second": second,
                "shared_identifiers": count,
                "shared_names": common_names,
            }
        )

    mixed = records["real_day_night_train"]
    require(
        mixed["timeofday"] == {"daytime": 16560, "night": 16560},
        "The mixed training manifest is not the reported 50/50 image split",
    )
    pool_rows = {r["name"]: r for k in ("daytime_train", "night_train") for r in rows_by_name[k]}
    for row in rows_by_name["real_day_night_train"]:
        pool = "daytime_train" if row["timeofday"] == "daytime" else "night_train"
        require(
            (row["split"], row["name"]) in identities[pool],
            "A mixed-training image is not in its recorded training pool",
        )

        require(
            all(
                row[k] == pool_rows[row["name"]][k]
                for k in ("num_objects", "scene", "weather", "timeofday")
            ),
            f"Mixed image metadata differs from source: {row['name']}",
        )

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


def audit_epoch(name, row):
    """Check all four loss terms and both development domains for each epoch."""
    epoch = int(row["epoch"])
    file = f"evaluation_epoch_{epoch:02d}.json"
    dev = read_json(ROOT / "results/development" / name / file)
    require(dev["epoch"] == epoch, f"Wrong epoch in {name}/{file}")
    for domain, size in (("daytime_dev", 3680), ("night_dev", 2802)):
        require(dev[domain]["num_images"] == size, f"Development size: {name}/{file}/{domain}")
        for key, suffix in (("map", "map"), ("map_50", "ap50")):
            metric = dev[domain][key]
            require(
                0 <= metric <= 1 and close(metric, row[f"{domain}_{suffix}"]),
                f"Development metric: {name}/{file}/{domain}/{key}",
            )
    terms = [
        float(row["train_loss_" + key])
        for key in ("classifier", "box_reg", "objectness", "rpn_box_reg")
    ]
    require(
        all(math.isfinite(x) and x >= 0 for x in terms)
        and close(sum(terms), row["train_total_loss"]),
        f"Loss components: {name}/{file}",
    )


def audit_results():
    """Recheck checkpoint selection and table values against saved files."""
    summary_path = ROOT / "results" / "final_test" / "final_test_summary.csv"
    summary_rows = read_csv(summary_path)
    summary = {row["experiment"]: row for row in summary_rows}
    require(
        len(summary_rows) == len(EXPERIMENTS) and set(summary) == set(EXPERIMENTS),
        "Final summary does not contain exactly the four reported experiments",
    )
    records = {}
    for name in EXPERIMENTS:
        history_path = ROOT / "results" / "training_history" / f"{name}_history.csv"
        final_path = ROOT / "results" / "final_test" / f"{name}.json"
        history = read_csv(history_path)
        require(
            [int(row["epoch"]) for row in history] == list(range(1, 6)),
            f"Expected five recorded epochs: {name}",
        )
        for entry in history:
            audit_epoch(name, entry)
        losses = [float(r["train_total_loss"]) for r in history]
        require(
            all(a > b for a, b in pairwise(losses)),
            f"Training loss does not follow the recorded decline: {name}",
        )
        # max() keeps the first epoch in a tie, matching the trainer's > comparison.
        best = max(history, key=lambda row: float(row["night_dev_map"]))
        final = read_json(final_path)
        row = summary[name]
        require(final["experiment"] == name, f"Experiment-name mismatch: {name}")
        require(
            int(best["epoch"]) == int(final["selected_epoch"]) == int(row["selected_epoch"]),
            f"Checkpoint selection differs from the night-development maximum: {name}",
        )
        require(
            int(best["epoch"]) == REPORTED_EPOCHS[name],
            f"Selected epoch differs from the final report: {name}",
        )
        require(
            close(best["night_dev_map"], final["night_dev_map"])
            and close(best["night_dev_map"], row["night_dev_map"]),
            f"Night-development mAP mismatch: {name}",
        )
        metrics = final["final_test"]
        require(int(metrics["num_images"]) == 3929, f"Wrong final-night image count: {name}")
        classes = metrics["per_class"]
        require(
            set(classes) == set(FOREGROUND)
            and all(
                classes[c]["class_id"] == i and 0 <= classes[c]["map"] <= 1
                for i, c in enumerate(FOREGROUND, 1)
            ),
            f"Invalid class AP: {name}",
        )
        require(
            close(sum(v["map"] for v in classes.values()) / len(classes), metrics["map"]),
            f"Mean of class AP differs from final mAP: {name}",
        )
        for key in ("map", "map_50", "map_75", "mar_100", "map_small", "map_medium", "map_large"):
            require(0 <= metrics[key] <= 1, f"Final metric outside [0,1]: {name}/{key}")
        for json_key, csv_key in (
            ("map", "final_night_map"),
            ("map_50", "final_night_ap50"),
            ("map_75", "final_night_ap75"),
            ("mar_100", "final_night_ar100"),
        ):
            require(
                close(metrics[json_key], row[csv_key]), f"Final metric mismatch: {name}/{json_key}"
            )
        require(
            close(metrics["images_per_second"], row["images_per_second"]),
            f"Throughput differs from the final summary: {name}",
        )
        records[name] = {
            "selected_epoch": int(best["epoch"]),
            "selection_metric": "night-development mAP at IoU 0.50:0.95",
            "day_dev_map_50_95": float(best["daytime_dev_map"]),
            "night_dev_map_50_95": float(best["night_dev_map"]),
            "last_night_dev_map_50_95": float(history[-1]["night_dev_map"]),
            "final_night_person_ap": classes["person"]["map"],
            "final_night_map_75": metrics["map_75"],
            "final_night_mar_100": metrics["mar_100"],
            "final_night_map_50_95": metrics["map"],
            "final_night_map_50": metrics["map_50"],
            "final_night_images": metrics["num_images"],
            "history_sha256": sha256(history_path),
            "final_json_sha256": sha256(final_path),
        }
    return records


def presentation_comparison(records):
    """Compute slides 9 and 10 using full-precision fractions before rounding."""
    a, b, c, d = (records[RUN_NAMES[k]] for k in "ABCD")
    key = "final_night_map_50_95"
    require(c[key] < b[key] < a[key] < d[key], "Final night ranking disagrees with slide 9.")
    require(d["day_dev_map_50_95"] < a["day_dev_map_50_95"], "Daytime trade-off changed.")
    require(
        c["final_night_person_ap"] > a["final_night_person_ap"], "Person AP comparison changed."
    )
    require(a[key] > 0, "A positive baseline is required for the relative change.")
    return {
        "final_night_change_pp_vs_A": {
            tag: 100 * (records[name][key] - a[key]) for tag, name in RUN_NAMES.items()
        },
        "D_vs_A_relative_gain_percent": 100 * (d[key] - a[key]) / a[key],
        "day_minus_night_dev_pp": {
            tag: 100 * (records[name]["day_dev_map_50_95"] - records[name]["night_dev_map_50_95"])
            for tag, name in RUN_NAMES.items()
        },
    }


def check_checkpoint_files(manifest):
    """Optionally check actual LFS objects; a pointer is never a usable model."""
    entries = manifest["selected_checkpoints"]
    require(
        len(entries) == len(EXPERIMENTS) and {e["experiment"] for e in entries} == set(EXPERIMENTS),
        "Expected one selected checkpoint per experiment",
    )
    checked = []
    for entry in manifest["selected_checkpoints"]:
        require(
            entry["path"] == f"outputs/experiments/{entry['experiment']}/best_night_map.pth",
            "Unexpected checkpoint path",
        )
        path = ROOT / entry["path"]
        require(path.is_file(), f"Checkpoint is missing: {entry['path']}")
        require(
            path.stat().st_size == entry["size_bytes"],
            f"Checkpoint size differs, or only an LFS pointer is present: {entry['path']}",
        )
        actual = sha256(path)
        require(actual == entry["sha256"], f"Checkpoint SHA-256 mismatch: {entry['path']}")
        checked.append({"path": entry["path"], "sha256": actual, "status": "verified"})
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "review" / "submission_audit.json"
    )
    parser.add_argument(
        "--check-checkpoints",
        action="store_true",
        help="Also hash the four selected checkpoint binaries; they must be downloaded first.",
    )
    args = parser.parse_args()
    manifests, overlaps, annotation_comparison = audit_manifests()
    results = audit_results()
    comparison = presentation_comparison(results)
    checkpoint_manifest = read_json(ROOT / "docs" / "reproducibility" / "checkpoint_manifest.json")
    checkpoints = (
        check_checkpoint_files(checkpoint_manifest) if args.check_checkpoints else "not_requested"
    )
    report = {
        "schema_version": 3,
        "status": "passed",
        "scope": "Recorded manifest/result consistency only; no model training or inference.",
        "annotation_comparison": annotation_comparison,
        "manifests": manifests,
        "image_identifier_overlap_checks": overlaps,
        "experiments": results,
        "presentation_comparison": comparison,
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
    for key in ("daytime_train", "real_day_night_train"):
        item = manifests[key]
        print(
            f"{key} | {item['images']:,} images | {item['manifest_box2d_annotations']:,} raw boxes"
        )
    for tag, name in RUN_NAMES.items():
        row = results[name]
        print(
            f"{tag} | epoch {row['selected_epoch']} | final night mAP "
            f"{row['final_night_map_50_95']:.2%} | person AP {row['final_night_person_ap']:.2%}"
        )
    print(
        f"D vs A: {comparison['final_night_change_pp_vs_A']['D']:+.2f} percentage points "
        f"({comparison['D_vs_A_relative_gain_percent']:.2f}% relative)."
    )
    print("No model training or inference was performed.")
    print(f"Audit JSON: {args.output}")


if __name__ == "__main__":
    main()
