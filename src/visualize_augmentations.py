import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from augmentations import (
    RealisticLowLightAugmentation,
    SimpleLowLightAugmentation,
)


SEED = 42
NUM_IMAGES = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "daytime_train.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "lowlight_augmentation_examples.png"
)


def tensor_to_image(tensor):
    return (
        tensor
        .permute(1, 2, 0)
        .numpy()
        .clip(0, 1)
    )


def main():
    random.seed(SEED)
    # The noise in C is drawn from PyTorch, not Python random.
    torch.manual_seed(SEED)

    dataframe = pd.read_csv(
        MANIFEST_PATH
    )

    samples = dataframe.sample(
        n=NUM_IMAGES,
        random_state=SEED,
    )

    simple_transform = (
        SimpleLowLightAugmentation(
            probability=1.0
        )
    )

    realistic_transform = (
        RealisticLowLightAugmentation(
            probability=1.0
        )
    )

    figure, axes = plt.subplots(
        NUM_IMAGES,
        3,
        figsize=(15, 10),
    )

    for row_index, (_, row) in enumerate(
        samples.iterrows()
    ):
        image = Image.open(
            PROJECT_ROOT / "data" / "bdd100k" / "images" / "100k"
            / row["split"] / f'{row["name"]}.jpg'
        ).convert("RGB")

        simple_image, _ = (
            simple_transform(
                image.copy(),
                {},
            )
        )

        realistic_image, _ = (
            realistic_transform(
                image.copy(),
                {},
            )
        )

        axes[
            row_index,
            0,
        ].imshow(image)

        axes[
            row_index,
            1,
        ].imshow(
            tensor_to_image(
                simple_image
            )
        )

        axes[
            row_index,
            2,
        ].imshow(
            tensor_to_image(
                realistic_image
            )
        )

        axes[
            row_index,
            0,
        ].set_ylabel(
            f"{row['weather']}\n"
            f"{row['scene']}"
        )

        for column in range(3):
            axes[
                row_index,
                column,
            ].axis("off")

    axes[0, 0].set_title(
        "Original Daytime"
    )

    axes[0, 1].set_title(
        "Simple Low-Light"
    )

    axes[0, 2].set_title(
        "Realistic Low-Light"
    )

    figure.suptitle(
        "Synthetic Low-Light Augmentation Strategies",
        fontsize=16,
    )

    plt.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight",
    )

    print(
        f"Saved augmentation figure to:"
    )

    print(
        OUTPUT_PATH
    )

    plt.show()


if __name__ == "__main__":
    main()
