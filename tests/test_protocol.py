"""Regression checks for the study protocol. Run with unittest discover -s tests."""
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_submission as audit
import extended_study as ext
from experiment_checks import canonical_config, check_resume, check_run, result_directory


class ProtocolTest(unittest.TestCase):
    def test_recorded_data(self):
        _, overlaps, counts = audit.audit_manifests()
        self.assertEqual(counts["mixed_minus_daytime_annotations"], -58498)
        self.assertTrue(all(x["shared_names"] == 0 for x in overlaps))
        results = audit.audit_results()
        self.assertEqual([x["selected_epoch"] for x in results.values()], [1, 5, 3, 4])
        for entry in results.values():
            self.assertTrue(0 <= entry["final_night_map_50_95"] <= 1)

    def test_history_and_first_maximum(self):
        rows = [{"epoch": i, "night_dev_map": v} for i, v in enumerate([.2, .2, .1], 1)]
        saved = {"epoch": 1, "best_night_map": .2, "config": {"experiment": {"name": "A"}}}
        check_run(saved, rows, "A", selected=True)
        check_run(dict(saved, epoch=3), rows, "A", selected=False)
        for changes in ({"epoch": 2}, {"best_night_map": .1}):
            with self.assertRaises(ValueError):
                check_run({**saved, **changes}, rows, "A", selected=True)
        for invalid in (rows[1:], rows + rows[-1:], [], rows + [{"epoch": 4, "night_dev_map": "nan"}]):
            with self.assertRaises(ValueError):
                check_run(saved, invalid, "A", selected=True)
        with self.assertRaises(ValueError):
            check_run(saved, rows, "D", selected=True)

    def test_legacy_config_and_resume(self):
        for name in ("baseline_daytime", "real_day_night"):
            old = {"data": {}, "training": {"epochs": 5}, "experiment": {"name": name}, "seed": 42}
            if name == "real_day_night":
                old["augmentation"] = {"name": "none"}
            updated = canonical_config(old)
            self.assertNotIn("augmentation", old["data"])
            self.assertEqual(updated["data"]["augmentation"], "none")
            updated["training"] = {"epochs": 6}
            check_resume(old, updated)
            for key, value in (("seed", 43), ("training", {"epochs": 4}),
                               ("data", {"augmentation": "simple_lowlight"})):
                with self.assertRaises(ValueError):
                    check_resume(old, {**updated, key: value})
        with self.assertRaises(ValueError):
            canonical_config({**old, "augmentation": {"name": "simple_lowlight"}})
        with self.assertRaises(ValueError):
            canonical_config({"data": {}, "experiment": {"name": "simple_lowlight"}})

    def test_output_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            out = result_directory(Path(folder), audit.EXPERIMENTS)
            path = out / "real_day_night.json"
            path.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                result_directory(out, audit.EXPERIMENTS)
            self.assertEqual(path.read_text(), "unchanged")

    def test_all_plans_and_no_partial_interval(self):
        keys = set()
        for variants in ext.GROUPS.values():
            for variant in variants:
                for seed in ext.SEEDS:
                    config = ext.config_for(variant, seed)
                    self.assertEqual(config["seed"], seed)
                    keys.add(config["output"]["directory"])
                    self.assertEqual(config["training"]["epochs"], 5)
                    self.assertNotIn("augmentation", config)
                    if variant in ext.CONTROLS:
                        self.assertEqual(config["data"]["augmentation"], ext.CONTROLS[variant])
                    if variant in ("D", "mobile_D"):
                        legacy = copy.deepcopy(config)
                        legacy["augmentation"] = {"name": "none"}
                        self.assertEqual(canonical_config(legacy), config)
        self.assertEqual(len(keys), 75)
        with self.assertRaises(ValueError):
            ext.interval([1, 2, 3, 4])
        self.assertEqual(ext.interval([3] * 5)["lower"], 3)
        with tempfile.TemporaryDirectory() as d, patch.object(ext, "OUT", Path(d)):
            ext.summarize()
            record = audit.read_json(Path(d) / "summary.json")
            self.assertFalse(record["complete"])
            self.assertFalse(record["paired_differences"])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                         "PyTorch and Torchvision required")
    def test_matched_controls(self):
        from augmentations import build_training_transform as build
        b, c = build("simple_lowlight"), build("realistic_lowlight")
        for key in ("B_c_b", "B_c_gamma", "B_c_both"):
            item = build(ext.CONTROLS[key])
            self.assertEqual(item.brightness_range, (b if key == "B_c_gamma" else c).brightness_range)
            self.assertEqual(item.gamma_range, (b if key == "B_c_b" else c).gamma_range)
            self.assertEqual(item.probability, .8)
        self.assertEqual(build(ext.CONTROLS["C_no_color"]).color_shift_probability, 0)


if __name__ == "__main__":
    unittest.main()
