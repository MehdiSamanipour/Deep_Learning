"""Slide 7. Compute COCO detection metrics over all images in one split."""

import time

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from dataset import ID_TO_CLASS


# Detach predictions and move them to the CPU for metric calculation.
def prepare_predictions(predictions):
    prepared = []

    for prediction in predictions:
        prepared.append(
            {
                "boxes": prediction["boxes"].detach().cpu(),
                "scores": prediction["scores"].detach().cpu(),
                "labels": prediction["labels"].detach().cpu(),
            }
        )

    return prepared


# Provide ground-truth boxes, classes and crowd flags to the metric backend.
def prepare_targets(targets):
    prepared = []

    for target in targets:
        prepared.append(
            {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "iscrowd": target["iscrowd"].detach().cpu(),
            }
        )

    return prepared


def tensor_to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())

    return float(value)


# Disable gradient tracking throughout evaluation.
@torch.inference_mode()
def evaluate_detector(
    model,
    data_loader,
    device,
    domain_name="evaluation",
):
    # Switch the detector to inference behaviour.
    model.eval()

    # Compute COCO-style box metrics and per-class AP with the faster COCO backend.
    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        # Keep the original TorchMetrics grid, distinct from the score cutoff.
        iou_thresholds=torch.linspace(0.50, 0.95, 10).tolist(),
        class_metrics=True,
        backend="faster_coco_eval",
    )

    num_images = 0
    total_inference_time = 0.0

    print()
    print("=" * 70)
    print(f"EVALUATING: {domain_name.upper()}")
    print("=" * 70)

    use_cuda = device.type == "cuda"

    for batch_index, (images, targets) in enumerate(
        data_loader,
        start=1,
    ):
        images_device = [
            image.to(
                device,
                non_blocking=use_cuda,
            )
            for image in images
        ]

        if use_cuda:
            torch.cuda.synchronize()

        # Time the forward pass after image transfer; exclude loading and metric computation.
        start_time = time.perf_counter()

        # Use mixed-precision inference on CUDA, matching the recorded evaluation setup.
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_cuda,
        ):
            predictions = model(images_device)

        if use_cuda:
            torch.cuda.synchronize()

        total_inference_time += time.perf_counter() - start_time

        predictions_cpu = prepare_predictions(predictions)

        targets_cpu = prepare_targets(targets)

        # Accumulate predictions and targets across batches before computing dataset metrics.
        metric.update(
            predictions_cpu,
            targets_cpu,
        )

        num_images += len(images)

        if batch_index % 10 == 0:
            print(f"Processed {num_images:,} images")

    # Calculate metrics only after all evaluation images have been processed.
    results = metric.compute()

    output = {
        "domain": domain_name,
        "num_images": num_images,
        "map": tensor_to_float(results["map"]),
        "map_50": tensor_to_float(results["map_50"]),
        "map_75": tensor_to_float(results["map_75"]),
        "map_small": tensor_to_float(results["map_small"]),
        "map_medium": tensor_to_float(results["map_medium"]),
        "map_large": tensor_to_float(results["map_large"]),
        "mar_100": tensor_to_float(results["mar_100"]),
        "inference_seconds": (total_inference_time),
        "images_per_second": (
            num_images / total_inference_time if total_inference_time > 0 else 0.0
        ),
        "per_class": {},
    }

    # TorchMetrics can squeeze one class to a scalar (e.g. the IoU example).
    # Flatten explicitly so a single class and the ten-class study use the same path.
    classes = results["classes"].reshape(-1)
    map_per_class = results["map_per_class"].reshape(-1)
    mar_per_class = results["mar_100_per_class"].reshape(-1)

    # Convert class IDs to readable category names for the saved results.
    for class_id, class_ap, class_ar in zip(
        classes,
        map_per_class,
        mar_per_class,
        strict=True,
    ):
        class_id_int = int(class_id.detach().cpu().item())

        class_name = ID_TO_CLASS.get(
            class_id_int,
            f"class_{class_id_int}",
        )

        output["per_class"][class_name] = {
            "class_id": class_id_int,
            "map": tensor_to_float(class_ap),
            "mar_100": tensor_to_float(class_ar),
        }

    return output


def print_evaluation_results(results):
    print()
    print("-" * 70)
    print(f"RESULTS: {results['domain']}")
    print("-" * 70)

    print(f"Images evaluated: {results['num_images']:,}")

    print(f"mAP [0.50:0.95]: {results['map'] * 100:.2f}%")

    print(f"AP50: {results['map_50'] * 100:.2f}%")

    print(f"AP75: {results['map_75'] * 100:.2f}%")

    print(f"AR@100: {results['mar_100'] * 100:.2f}%")

    print(f"Inference speed: {results['images_per_second']:.2f} images/s")

    print()
    print("AP by class [IoU 0.50:0.95]:")

    for class_name, class_results in results["per_class"].items():
        class_map = class_results["map"]

        if class_map < 0:
            display_value = "N/A"
        else:
            display_value = f"{class_map * 100:.2f}%"

        print(f"  {class_name:15s}: {display_value}")
