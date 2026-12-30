"""Slide 3. Rebuild the BDD100K partitions in an isolated review directory."""

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

# Use a fixed seed to make the training/development split repeatable.
SEED = 42
DEV_RATIO = 0.10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "bdd100k"

IMAGE_ROOT = DATA_ROOT / "images" / "100k"
LABEL_ROOT = DATA_ROOT / "labels" / "100k"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "review" / "metrics"


def load_annotation(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_image_path(split, annotation):
    image_name = annotation["name"] + ".jpg"
    return IMAGE_ROOT / split / image_name


# Count box annotations before dataset-loader category and invalid-box filtering.
def extract_objects(annotation):
    objects = []

    for frame in annotation.get("frames", []):
        for obj in frame.get("objects", []):
            box = obj.get("box2d")

            if box is None:
                continue

            objects.append(obj.get("category", "unknown"))

    return objects


# Inspect time-of-day, weather, scenes, object categories and missing images.
def inspect_split(split):
    label_dir = LABEL_ROOT / split

    # Sort annotation paths so sampling starts from a consistent order.
    json_files = sorted(label_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No per-image JSON annotations found under {label_dir}.")

    rows = []

    time_counts = Counter()
    weather_counts = Counter()
    scene_counts = Counter()
    object_counts = Counter()

    missing_images = []

    print()
    print("=" * 70)
    print(f"ANALYSING {split.upper()} SPLIT")
    print("=" * 70)

    for index, json_path in enumerate(json_files, start=1):
        annotation = load_annotation(json_path)

        attributes = annotation.get("attributes", {})

        timeofday = attributes.get("timeofday", "undefined")
        weather = attributes.get("weather", "undefined")
        scene = attributes.get("scene", "undefined")

        image_path = get_image_path(split, annotation)

        # Record missing image files for inspection before training.
        if not image_path.exists():
            missing_images.append(str(image_path))

        objects = extract_objects(annotation)

        time_counts[timeofday] += 1
        weather_counts[weather] += 1
        scene_counts[scene] += 1

        object_counts.update(objects)

        rows.append(
            {
                "split": split,
                "name": annotation["name"],
                "timeofday": timeofday,
                "weather": weather,
                "scene": scene,
                "num_objects": len(objects),
            }
        )

        if index % 10000 == 0:
            print(f"Processed {index:,} annotations")

    dataframe = pd.DataFrame(rows)

    print()
    print(f"Annotated samples: {len(dataframe):,}")
    print(f"Missing images:    {len(missing_images):,}")

    print()
    print("Time of day:")
    for key, value in time_counts.most_common():
        print(f"  {key:15s}: {value:,}")

    print()
    print("Weather:")
    for key, value in weather_counts.most_common():
        print(f"  {key:15s}: {value:,}")

    print()
    print("Scene:")
    for key, value in scene_counts.most_common():
        print(f"  {key:15s}: {value:,}")

    print()
    print("Object categories:")
    for key, value in object_counts.most_common():
        print(f"  {key:20s}: {value:,}")

    return dataframe, missing_images


# Shuffle a time-of-day subset with the fixed seed, then reserve development samples.
def deterministic_split(dataframe, dev_ratio=0.10):
    rng = random.Random(SEED)

    indices = list(dataframe.index)
    rng.shuffle(indices)

    dev_size = int(len(indices) * dev_ratio)

    dev_indices = indices[:dev_size]
    train_indices = indices[dev_size:]

    train_df = dataframe.loc[train_indices].reset_index(drop=True)
    dev_df = dataframe.loc[dev_indices].reset_index(drop=True)

    return train_df, dev_df


# Write image identifiers and metadata for subsequent training and evaluation.
def save_manifest(dataframe, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    dataframe.to_csv(path, index=False)

    print(f"{filename:30s}: {len(dataframe):,} samples")


def main():
    random.seed(SEED)

    train_df, train_missing = inspect_split("train")
    val_df, val_missing = inspect_split("val")

    if train_missing or val_missing:
        raise RuntimeError("Some annotation files do not have matching images.")

    print()
    print("=" * 70)
    print("CREATING PROJECT SPLITS")
    print("=" * 70)

    # Reconstruct only the groups used by A-D. Global machine paths are
    # unnecessary because the dataset reads each file by split and image ID.
    for domain in ("daytime", "night"):
        pool = train_df[train_df["timeofday"] == domain].copy()
        train, dev = deterministic_split(pool, DEV_RATIO)
        save_manifest(train, f"{domain}_train.csv")
        save_manifest(dev, f"{domain}_dev.csv")

    val_night = val_df[val_df["timeofday"] == "night"].reset_index(drop=True)
    save_manifest(val_night, "official_val_night_FINAL_TEST.csv")
    print("Use the validation night images only after model selection.")


if __name__ == "__main__":
    main()
