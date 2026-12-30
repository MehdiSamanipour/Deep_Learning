"""Read labelled BDD100K frames and build detection targets for slides 2 and 3."""

import json
import math
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from study import FOREGROUND

CLASSES = ["__background__", *FOREGROUND]

CLASS_TO_ID = {class_name: class_id for class_id, class_name in enumerate(CLASSES)}

ID_TO_CLASS = {class_id: class_name for class_name, class_id in CLASS_TO_ID.items()}


class BDD100KDetectionDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        data_root,
        transform=None,
    ):
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.transform = transform

        self.samples = pd.read_csv(self.manifest_path)

        # Validate the manifest fields needed to identify each image and annotation.
        required_columns = {
            "split",
            "name",
            "timeofday",
        }

        missing_columns = required_columns - set(self.samples.columns)

        if missing_columns:
            raise ValueError(f"Manifest is missing columns: {missing_columns}")

    def __len__(self):
        return len(self.samples)

    # Read the legacy per-image JSON annotation from the configured data root.
    def _load_annotation(self, split, name):
        annotation_path = self.data_root / "labels" / "100k" / split / f"{name}.json"

        with open(
            annotation_path,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    # Load the matching image as RGB using its split and image identifier.
    def _load_image(self, split, name):
        image_path = self.data_root / "images" / "100k" / split / f"{name}.jpg"

        with Image.open(image_path) as image:
            return image.convert("RGB")

    def _build_target(
        self,
        annotation,
        image_width,
        image_height,
        index,
    ):
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for frame in annotation.get("frames", []):
            for obj in frame.get("objects", []):
                category = obj.get("category")
                box = obj.get("box2d")

                # Ignore categories outside the configured class mapping.
                if category not in FOREGROUND:
                    continue

                # Ignore missing or incomplete boxes as well as invalid dimensions.
                if not isinstance(box, dict):
                    continue
                try:
                    x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue

                # Reject non-finite coordinates before clipping can hide them.
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                    continue

                # Clip all four box coordinates to the valid image boundaries.
                x1 = max(0.0, min(x1, image_width))
                y1 = max(0.0, min(y1, image_height))
                x2 = max(0.0, min(x2, image_width))
                y2 = max(0.0, min(y2, image_height))

                # Discard boxes with zero or negative width or height.
                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(CLASS_TO_ID[category])
                areas.append((x2 - x1) * (y2 - y1))

                obj_attributes = obj.get("attributes", {})
                # Carry the crowd flag into the detection target for evaluation.
                crowd_value = int(bool(obj_attributes.get("crowd", False)))
                iscrowd.append(crowd_value)

        # Create correctly shaped tensors, including empty targets when no valid boxes remain.
        if boxes:
            boxes_tensor = torch.tensor(
                boxes,
                dtype=torch.float32,
            )
            labels_tensor = torch.tensor(
                labels,
                dtype=torch.int64,
            )
            areas_tensor = torch.tensor(
                areas,
                dtype=torch.float32,
            )
            iscrowd_tensor = torch.tensor(
                iscrowd,
                dtype=torch.int64,
            )
        else:
            boxes_tensor = torch.zeros(
                (0, 4),
                dtype=torch.float32,
            )
            labels_tensor = torch.zeros(
                (0,),
                dtype=torch.int64,
            )
            areas_tensor = torch.zeros(
                (0,),
                dtype=torch.float32,
            )
            iscrowd_tensor = torch.zeros(
                (0,),
                dtype=torch.int64,
            )

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(
                [index],
                dtype=torch.int64,
            ),
            "area": areas_tensor,
            "iscrowd": iscrowd_tensor,
        }

        return target

    def __getitem__(self, index):
        row = self.samples.iloc[index]

        split = row["split"]
        name = row["name"]

        image = self._load_image(split, name)
        annotation = self._load_annotation(split, name)

        image_width, image_height = image.size

        target = self._build_target(
            annotation,
            image_width,
            image_height,
            index,
        )

        # Apply augmentation when configured; otherwise only convert RGB values to a tensor.
        if self.transform is not None:
            image, target = self.transform(image, target)
        else:
            image = F.to_tensor(image)

        return image, target


# Keep samples as lists because images can contain different numbers of objects.
def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
