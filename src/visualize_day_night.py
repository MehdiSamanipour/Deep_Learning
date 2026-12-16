import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from PIL import Image


SEED = 42
NUM_SAMPLES_PER_DOMAIN = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DAYTIME_MANIFEST = METRICS_DIR / "daytime_train.csv"
NIGHT_MANIFEST = METRICS_DIR / "night_train.csv"

OUTPUT_FIGURE = FIGURE_DIR / "day_vs_night_examples.png"


CLASS_COLORS = {
    "person": "red",
    "rider": "orange",
    "car": "lime",
    "truck": "yellow",
    "bus": "cyan",
    "train": "magenta",
    "motor": "blue",
    "bike": "purple",
    "traffic light": "deepskyblue",
    "traffic sign": "gold",
}


def load_annotation(json_path):
    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_objects(annotation):
    objects = []

    for frame in annotation.get("frames", []):
        for obj in frame.get("objects", []):
            box = obj.get("box2d")

            if box is None:
                continue

            objects.append(
                {
                    "category": obj.get("category", "unknown"),
                    "x1": box["x1"],
                    "y1": box["y1"],
                    "x2": box["x2"],
                    "y2": box["y2"],
                }
            )

    return objects


def select_samples(dataframe, number_of_samples):
    eligible = dataframe[
        dataframe["num_objects"] > 0
    ].copy()

    return eligible.sample(
        n=number_of_samples,
        random_state=SEED,
    )


def draw_image(ax, row, domain_name):
    # Resolve paths locally, just like the training dataset.
    root = PROJECT_ROOT / "data" / "bdd100k"
    image_path = root / "images" / "100k" / row["split"] / f'{row["name"]}.jpg'
    json_path = root / "labels" / "100k" / row["split"] / f'{row["name"]}.json'

    image = Image.open(image_path).convert("RGB")
    annotation = load_annotation(json_path)

    objects = extract_objects(annotation)

    ax.imshow(image)

    for obj in objects:
        x1 = obj["x1"]
        y1 = obj["y1"]
        x2 = obj["x2"]
        y2 = obj["y2"]

        width = x2 - x1
        height = y2 - y1

        category = obj["category"]

        color = CLASS_COLORS.get(
            category,
            "white",
        )

        rectangle = patches.Rectangle(
            (x1, y1),
            width,
            height,
            linewidth=1.3,
            edgecolor=color,
            facecolor="none",
        )

        ax.add_patch(rectangle)

        ax.text(
            x1,
            max(0, y1 - 4),
            category,
            fontsize=6,
            color="black",
            bbox={
                "facecolor": color,
                "alpha": 0.75,
                "pad": 1,
            },
        )

    ax.set_title(
        f"{domain_name}\n"
        f"{row['weather']} | {row['scene']}",
        fontsize=10,
    )

    ax.axis("off")


def main():
    random.seed(SEED)

    daytime_df = pd.read_csv(DAYTIME_MANIFEST)
    night_df = pd.read_csv(NIGHT_MANIFEST)

    daytime_samples = select_samples(
        daytime_df,
        NUM_SAMPLES_PER_DOMAIN,
    )

    night_samples = select_samples(
        night_df,
        NUM_SAMPLES_PER_DOMAIN,
    )

    fig, axes = plt.subplots(
        NUM_SAMPLES_PER_DOMAIN,
        2,
        figsize=(14, 10),
    )

    for row_index in range(NUM_SAMPLES_PER_DOMAIN):
        daytime_row = daytime_samples.iloc[row_index]
        night_row = night_samples.iloc[row_index]

        draw_image(
            axes[row_index, 0],
            daytime_row,
            "Real Daytime",
        )

        draw_image(
            axes[row_index, 1],
            night_row,
            "Real Night",
        )

    fig.suptitle(
        "BDD100K Daytime and Night-Time Detection Examples",
        fontsize=16,
        fontweight="bold",
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        OUTPUT_FIGURE,
        dpi=200,
        bbox_inches="tight",
    )

    print("=" * 70)
    print("DAY / NIGHT VISUALIZATION")
    print("=" * 70)

    print()
    print("Daytime samples:")
    for _, row in daytime_samples.iterrows():
        print(
            f"  {row['name']} | "
            f"{row['weather']} | "
            f"{row['scene']} | "
            f"{row['num_objects']} objects"
        )

    print()
    print("Night samples:")
    for _, row in night_samples.iterrows():
        print(
            f"  {row['name']} | "
            f"{row['weather']} | "
            f"{row['scene']} | "
            f"{row['num_objects']} objects"
        )

    print()
    print(f"Figure saved to:")
    print(OUTPUT_FIGURE)

    plt.show()


if __name__ == "__main__":
    main()
