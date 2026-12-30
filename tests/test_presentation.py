"""Verify the A-D configuration, slide examples and published comparison offline."""

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_submission import audit_results, presentation_comparison
from experiment_checks import check_split, with_run_root
from study import CONFIG_FILES, FOREGROUND, RUN_NAMES


def installed(*packages):
    return all(importlib.util.find_spec(name) is not None for name in packages)


class PresentationResults(unittest.TestCase):
    def test_slide_table_matches_selected_epochs_and_unrounded_scores(self):
        records = audit_results()
        table = (
            (ROOT / "README.md")
            .read_text(encoding="utf-8")
            .split("## 9. ", 1)[1]
            .split("## 10.", 1)[0]
        )
        rows = [line for line in table.splitlines() if re.match(r"^\| [A-D] \|", line)]
        self.assertEqual(len(rows), 4)
        for tag, line in zip("ABCD", rows, strict=True):
            record = records[RUN_NAMES[tag]]
            fields = (
                "day_dev_map_50_95",
                "night_dev_map_50_95",
                "final_night_map_50_95",
                "final_night_map_50",
                "final_night_map_75",
                "final_night_mar_100",
            )
            expected = [tag, str(record["selected_epoch"]), *(f"{record[k]:.2%}" for k in fields)]
            actual = [v.strip().strip("*") for v in line.strip("|").split("|")]
            self.assertEqual(actual, expected)
        changes = presentation_comparison(records)
        self.assertEqual(
            [round(x, 2) for x in changes["final_night_change_pp_vs_A"].values()],
            [0.00, -0.73, -1.92, 3.75],
        )
        self.assertAlmostEqual(changes["D_vs_A_relative_gain_percent"], 23.45, places=2)
        for tag, person in (("A", 17.13), ("C", 18.23)):
            self.assertAlmostEqual(
                100 * records[RUN_NAMES[tag]]["final_night_person_ap"], person, places=2
            )

    @unittest.skipUnless(installed("yaml"), "Requires PyYAML")
    def test_four_configurations(self):
        import yaml

        self.assertEqual(len(FOREGROUND), 10)
        self.assertEqual(
            set(CONFIG_FILES.values()), {p.name for p in (ROOT / "configs").glob("*.yaml")}
        )
        policies = {"A": "none", "B": "simple_lowlight", "C": "realistic_lowlight", "D": "none"}
        for tag, name in RUN_NAMES.items():
            config = yaml.safe_load(
                (ROOT / "configs" / CONFIG_FILES[name]).read_text(encoding="utf-8-sig")
            )
            self.assertEqual(config["experiment"]["name"], name)
            self.assertEqual(config["seed"], 42)
            self.assertEqual(
                config["model"], {"num_classes": 11, "min_size": 640, "max_size": 1024}
            )
            self.assertEqual(
                config["training"],
                {
                    "epochs": 5,
                    "batch_size": 4,
                    "learning_rate": 0.005,
                    "momentum": 0.9,
                    "weight_decay": 0.0005,
                    "num_workers": 2,
                    "amp": True,
                    "log_every": 100,
                },
            )
            self.assertEqual(
                config["evaluation"], {"score_threshold": 0.001, "batch_size": 4, "num_workers": 2}
            )
            data = config["data"]
            training = "real_day_night_train" if tag == "D" else "daytime_train"
            self.assertEqual(data["train_manifest"], f"outputs/metrics/{training}.csv")
            self.assertEqual(data["augmentation"], policies[tag])
            for group in ("daytime_dev", "night_dev"):
                self.assertEqual(data[group + "_manifest"], f"outputs/metrics/{group}.csv")
            new = with_run_root(config, "outputs/reproduction/run_01")
            self.assertEqual(new["output"]["directory"], f"outputs/reproduction/run_01/{name}")
            self.assertEqual(config["output"]["directory"], f"outputs/experiments/{name}")

    @unittest.skipUnless(installed("pandas"), "Requires pandas")
    def test_split_order_and_mixed_sample(self):
        import pandas as pd

        from analyze_bdd100k import DEV_RATIO, deterministic_split
        from create_real_day_night_manifest import make_mix

        def load(stem):
            return pd.read_csv(ROOT / "outputs/metrics" / f"{stem}.csv")

        pools = []
        for domain in ("daytime", "night"):
            train, dev = load(domain + "_train"), load(domain + "_dev")
            ordered = pd.concat([train, dev], ignore_index=True).sort_values("name")
            rebuilt_train, rebuilt_dev = deterministic_split(ordered, DEV_RATIO)
            pd.testing.assert_frame_equal(train, rebuilt_train)
            pd.testing.assert_frame_equal(dev, rebuilt_dev)
            pools.append(train)
        mixed = make_mix(*pools)
        check_split(mixed, "train", {"daytime": 16560, "night": 16560})
        pd.testing.assert_frame_equal(mixed, load("real_day_night_train"))
        with self.assertRaises(ValueError):
            make_mix(pools[0], load("official_val_night_FINAL_TEST"))


@unittest.skipUnless(installed("torch", "torchvision", "PIL", "pandas"), "Requires vision packages")
class DetectionExamples(unittest.TestCase):
    def test_target_filtering_and_pixel_transforms(self):
        import torch
        from PIL import Image

        from augmentations import build_training_transform
        from dataset import BDD100KDetectionDataset

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            images = folder / "images/100k/train"
            labels = folder / "labels/100k/train"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            manifest = folder / "test.csv"
            manifest.write_text("split,name,timeofday\ntrain,frame,daytime\n", encoding="utf-8")
            Image.new("RGB", (10, 10), (204, 204, 204)).save(images / "frame.jpg")
            box = {"x1": -2, "x2": 8, "y1": 0, "y2": 12}
            objects = [
                {"category": "person", "box2d": box},
                {"category": "sky", "box2d": box},
                {"category": "car", "box2d": {**box, "x2": 0}},
                {"category": "bus"},
                {"category": "truck", "box2d": {"x1": 1}},
                {"category": "car", "box2d": {**box, "x2": "nan"}},
                {"category": "__background__", "box2d": box},
            ]
            (labels / "frame.json").write_text(
                json.dumps({"frames": [{"objects": objects}]}), encoding="utf-8"
            )
            ds = BDD100KDetectionDataset(manifest, folder)
            original, target = ds[0]
            self.assertEqual(target["boxes"].tolist(), [[0, 0, 8, 10]])
            self.assertEqual(target["labels"].tolist(), [1])
            self.assertEqual(target["area"].tolist(), [80])
            self.assertEqual(tuple(ds._build_target({}, 10, 10, 0)["boxes"].shape), (0, 4))
            self.assertIsNone(build_training_transform("none"))
            for policy in ("simple_lowlight", "realistic_lowlight"):
                transform = build_training_transform(policy)
                self.assertEqual(transform.probability, 0.8)
                if policy == "simple_lowlight":
                    self.assertEqual(transform.brightness_range, (0.25, 0.65))
                    self.assertEqual(transform.gamma_range, (1.3, 2.2))
                else:
                    self.assertEqual(transform.brightness_range, (0.20, 0.60))
                    self.assertEqual(transform.gamma_range, (1.4, 2.4))
                    self.assertEqual(transform.noise_std_range, (0.005, 0.035))
                    self.assertEqual(transform.blur_probability, 0.30)
                    self.assertEqual(transform.color_shift_probability, 0.50)
                    self.assertEqual(transform.glare_probability, 0.25)
                with patch("augmentations.random.random", return_value=0.81):
                    bypassed, _ = transform(ds._load_image("train", "frame"), target)
                    torch.testing.assert_close(bypassed, original)
                transform.brightness_range = (0.5, 0.5)
                transform.gamma_range = (2.0, 2.0)
                ds.transform = transform
                torch.manual_seed(42)
                with patch("augmentations.random.random", return_value=0.1):
                    transformed, new = ds[0]
                for key in target:
                    torch.testing.assert_close(target[key], new[key])
                if policy == "simple_lowlight":
                    self.assertAlmostEqual(float(transformed.mean()), 0.16, delta=1 / 255)
                else:
                    self.assertLess(float(transformed.min()), float(transformed.max()))
                    self.assertTrue(bool(((0 <= transformed) & (transformed <= 1)).all()))

    @unittest.skipUnless(installed("torchmetrics", "yaml"), "Requires TorchMetrics and PyYAML")
    def test_selection_paths_for_published_and_fresh_runs(self):
        import shutil
        from unittest.mock import MagicMock

        import torch

        import final_evaluate as final
        from train import load_config

        data, _ = final.build_final_test_loader()
        self.assertEqual(len(data), 3929)
        self.assertIsNone(data.transform)
        self.assertEqual(final.SCORE_THRESHOLD, 0.001)
        records = audit_results()
        with tempfile.TemporaryDirectory() as work:
            for name in RUN_NAMES.values():
                original = load_config(ROOT / "configs" / CONFIG_FILES[name])
                # Simulate both layouts without opening or requiring any weights.
                for root in (None, Path(work)):
                    path = final.selected_paths(root)[name]
                    if root is not None:
                        path.parent.mkdir(parents=True)
                        shutil.copy(
                            ROOT / "results/training_history" / f"{name}_history.csv",
                            path.parent / "history.csv",
                        )
                    checkpoint = {
                        "epoch": records[name]["selected_epoch"],
                        "best_night_map": records[name]["night_dev_map_50_95"],
                        "config": with_run_root(original, root),
                        "model_state_dict": {},
                    }
                    model = MagicMock()
                    with (
                        patch.object(torch, "load", return_value=checkpoint),
                        patch.object(final, "build_model", return_value=model),
                    ):
                        _, epoch, score = final.load_selected_model(
                            path, torch.device("cpu"), name, root
                        )
                    self.assertEqual(epoch, checkpoint["epoch"])
                    self.assertEqual(score, checkpoint["best_night_map"])
                    model.load_state_dict.assert_called_once_with({}, strict=True)
                    model.eval.assert_called_once()

    def test_detector_structure_without_pretrained_download(self):
        import torch
        from torchvision.models.detection import (
            FasterRCNN,
            FasterRCNN_ResNet50_FPN_Weights,
        )

        from model import build_model

        # Inspect the actual pretrained architecture while skipping all weight I/O.
        with (
            patch.object(FasterRCNN_ResNet50_FPN_Weights, "get_state_dict", return_value={}),
            patch.object(FasterRCNN, "load_state_dict"),
            torch.device("meta"),
        ):
            detector = build_model()
        self.assertEqual(sum(p.numel() for p in detector.parameters()), 41345286)
        self.assertEqual(sum(p.numel() for p in detector.parameters() if p.requires_grad), 41122886)
        self.assertEqual(detector.roi_heads.box_predictor.cls_score.out_features, 11)
        self.assertEqual(detector.roi_heads.box_predictor.bbox_pred.out_features, 44)
        self.assertEqual(detector.roi_heads.box_roi_pool.output_size, (7, 7))
        sizes = detector.eval().transform([torch.zeros(3, 720, 1280)])[0].image_sizes
        self.assertEqual(sizes, [(576, 1024)])

    @unittest.skipUnless(installed("torchmetrics", "faster_coco_eval"), "Requires COCO metrics")
    def test_slide_seven_iou_with_one_class(self):
        import torch
        from torchvision.ops import box_iou

        from evaluate import evaluate_detector

        reference = torch.tensor([[0.0, 0, 8, 10]])
        predicted = torch.tensor([[2.0, 0, 10, 10]])
        self.assertAlmostEqual(float(box_iou(reference, predicted).item()), 0.6)
        labels = torch.tensor([1])
        target = {"boxes": reference, "labels": labels, "iscrowd": torch.tensor([0])}

        class FixedPrediction(torch.nn.Module):
            def forward(self, images):
                return [{"boxes": predicted, "labels": labels, "scores": torch.tensor([0.9])}]

        loader = [([torch.zeros(3, 10, 10)], [target])]
        outcome = evaluate_detector(
            FixedPrediction(), loader, torch.device("cpu"), "Slide 7 example"
        )
        self.assertEqual(outcome["map_50"], 1.0)
        self.assertEqual(outcome["map_75"], 0.0)
        self.assertEqual(set(outcome["per_class"]), {"person"})


if __name__ == "__main__":
    unittest.main()
