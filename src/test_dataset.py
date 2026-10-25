from pathlib import Path

from torch.utils.data import DataLoader

from dataset import (
    BDD100KDetectionDataset,
    ID_TO_CLASS,
    detection_collate_fn,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data" / "bdd100k"

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "daytime_train.csv"
)


def main():
    dataset = BDD100KDetectionDataset(
        manifest_path=MANIFEST_PATH,
        data_root=DATA_ROOT,
    )

    print("=" * 70)
    print("BDD100K PYTORCH DATASET TEST")
    print("=" * 70)

    print()
    print(f"Dataset size: {len(dataset):,}")

    image, target = dataset[0]

    print()
    print("Single sample:")
    print(f"Image shape: {tuple(image.shape)}")
    print(f"Image dtype: {image.dtype}")
    print(
        f"Image range: "
        f"{image.min().item():.4f} - "
        f"{image.max().item():.4f}"
    )

    print()
    print(f"Boxes shape:  {tuple(target['boxes'].shape)}")
    print(f"Labels shape: {tuple(target['labels'].shape)}")
    print(f"Areas shape:  {tuple(target['area'].shape)}")

    print()
    print("Objects:")

    for box, label in zip(
        target["boxes"],
        target["labels"],
    ):
        class_name = ID_TO_CLASS[
            int(label.item())
        ]

        coordinates = [
            round(value, 1)
            for value in box.tolist()
        ]

        print(
            f"  {class_name:15s} "
            f"{coordinates}"
        )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    images, targets = next(
        iter(loader)
    )

    print()
    print("DataLoader test:")
    print(f"Batch images:  {len(images)}")
    print(f"Batch targets: {len(targets)}")

    for index, batch_image in enumerate(images):
        print(
            f"  Image {index}: "
            f"{tuple(batch_image.shape)}"
        )

    print()
    print("=" * 70)
    print("DATASET TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
