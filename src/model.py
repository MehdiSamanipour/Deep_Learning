"""Slide 6. Faster R-CNN with a COCO-pretrained ResNet-50 and feature pyramid."""

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from study import FOREGROUND

NUM_CLASSES = len(FOREGROUND) + 1


def build_model(
    num_classes=NUM_CLASSES,
    min_size=640,
    max_size=1024,
    architecture="resnet50_fpn",
):
    """Reuse the proposal network and RoIAlign, then replace the prediction head."""
    # A-D use the original three trainable residual stages (layer2 to layer4).
    if architecture != "resnet50_fpn":
        raise ValueError(f"The four recorded runs use resnet50_fpn, got {architecture!r}.")
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        trainable_backbone_layers=3,
        min_size=min_size,
        max_size=max_size,
    )

    # The head assigns a class and refines each box. Torchvision applies
    # class-wise non-maximum suppression to the detections at inference.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
