"""Regression checks for the study protocol. Run with unittest discover -s tests."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import audit_submission as audit
from experiment_checks import (
    canonical_config,
    check_resume,
    check_run,
    result_directory,
)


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
        rows = [{"epoch": i, "night_dev_map": v} for i, v in enumerate([0.2, 0.2, 0.1], 1)]
        saved = {"epoch": 1, "best_night_map": 0.2, "config": {"experiment": {"name": "A"}}}
        check_run(saved, rows, "A", selected=True)
        check_run(dict(saved, epoch=3), rows, "A", selected=False)
        for changes in ({"epoch": 2}, {"best_night_map": 0.1}):
            with self.assertRaises(ValueError):
                check_run({**saved, **changes}, rows, "A", selected=True)
        for invalid in (
            rows[1:],
            rows + rows[-1:],
            [],
            rows + [{"epoch": 4, "night_dev_map": "nan"}],
        ):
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
            for key, value in (
                ("seed", 43),
                ("training", {"epochs": 4}),
                ("data", {"augmentation": "simple_lowlight"}),
            ):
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


if __name__ == "__main__":
    unittest.main()
