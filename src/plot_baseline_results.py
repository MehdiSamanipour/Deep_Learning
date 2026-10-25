import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "baseline_daytime"
)

HISTORY_PATH = (
    EXPERIMENT_DIR
    / "history.csv"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOSS_FIGURE = (
    FIGURE_DIR
    / "baseline_training_loss.png"
)

MAP_FIGURE = (
    FIGURE_DIR
    / "baseline_dev_map.png"
)

SUMMARY_PATH = (
    EXPERIMENT_DIR
    / "baseline_summary.json"
)


def main():
    history = pd.read_csv(
        HISTORY_PATH
    )

    print("=" * 70)
    print("BASELINE TRAINING SUMMARY")
    print("=" * 70)

    print()
    print(history.to_string(index=False))

    best_index = (
        history["night_dev_map"]
        .idxmax()
    )

    best_row = history.loc[
        best_index
    ]

    best_epoch = int(
        best_row["epoch"]
    )

    best_night_map = (
        best_row["night_dev_map"]
        * 100
    )

    corresponding_day_map = (
        best_row["daytime_dev_map"]
        * 100
    )

    domain_gap = (
        corresponding_day_map
        - best_night_map
    )

    print()
    print(
        f"Best epoch by Night Dev mAP: "
        f"{best_epoch}"
    )

    print(
        f"Night Dev mAP: "
        f"{best_night_map:.2f}%"
    )

    print(
        f"Day Dev mAP at same epoch: "
        f"{corresponding_day_map:.2f}%"
    )

    print(
        f"Day-to-night mAP gap: "
        f"{domain_gap:.2f} percentage points"
    )

    plt.figure(
        figsize=(7, 4.5)
    )

    plt.plot(
        history["epoch"],
        history["train_total_loss"],
        marker="o",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Average Training Loss")
    plt.title(
        "Baseline Faster R-CNN Training Loss"
    )

    plt.xticks(
        history["epoch"]
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        LOSS_FIGURE,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    plt.figure(
        figsize=(7, 4.5)
    )

    plt.plot(
        history["epoch"],
        history["daytime_dev_map"] * 100,
        marker="o",
        label="Daytime Dev",
    )

    plt.plot(
        history["epoch"],
        history["night_dev_map"] * 100,
        marker="o",
        label="Night Dev",
    )

    plt.xlabel("Epoch")
    plt.ylabel("mAP [0.50:0.95] (%)")
    plt.title(
        "Baseline Development Performance"
    )

    plt.xticks(
        history["epoch"]
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        MAP_FIGURE,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    summary = {
        "best_epoch": best_epoch,
        "best_night_dev_map_percent": (
            best_night_map
        ),
        "daytime_dev_map_at_best_epoch_percent": (
            corresponding_day_map
        ),
        "domain_gap_percentage_points": (
            domain_gap
        ),
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print()
    print("Saved figures:")
    print(LOSS_FIGURE)
    print(MAP_FIGURE)

    print()
    print("Saved summary:")
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
