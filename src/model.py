from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# Ten foreground categories plus the background class.
NUM_CLASSES = 11


def build_model(
    num_classes=NUM_CLASSES,
    min_size=640,
    max_size=1024,
    architecture="resnet50_fpn",
):
    # Keep the historical default unchanged; the second backbone is only
    # selected by the isolated follow-up configurations.
    # Build the main COCO-pretrained detector; inherit Torchvision backbone-freezing defaults.
    if architecture == "resnet50_fpn":
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
        )
    # Select the alternative backbone only for the isolated follow-up experiments.
    elif architecture == "mobilenet_v3_fpn":
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    in_features = (
        model.roi_heads
        .box_predictor
        .cls_score
        .in_features
    )

    # Replace the COCO predictor with a new head for the BDD100K categories.
    model.roi_heads.box_predictor = (
        FastRCNNPredictor(
            in_features,
            num_classes,
        )
    )

    return model
