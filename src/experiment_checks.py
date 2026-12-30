"""Small checks shared by training, evaluation and historical checkpoint audits."""

import math
from pathlib import Path

from study import RUN_NAMES


def with_run_root(config, run_root):
    """Use the same run directory for training, resuming and final evaluation."""
    if run_root is None:
        return config
    name = config["experiment"]["name"]
    if name not in RUN_NAMES.values():
        raise ValueError("Use one of the four A-D experiment names with --run-root.")
    directory = (Path(run_root) / name).as_posix()
    return {**config, "output": {**config["output"], "directory": directory}}


def check_split(samples, split, time_counts):
    """Fail before a run if its image count, domain balance or partition changed."""
    if (
        not samples["split"].eq(split).all()
        or samples["name"].isna().any()
        or samples["name"].duplicated().any()
        or samples["timeofday"].value_counts(dropna=False).to_dict() != time_counts
    ):
        raise ValueError(f"Expected unique {split} images with counts {time_counts}.")


def canonical_config(config):
    """Interpret earlier A/D metadata exactly as the original trainer did."""
    out = dict(config)
    data = dict(out["data"])
    if "augmentation" in out:
        legacy = out.pop("augmentation")
        # Only D used the original top-level 'none'. Do not silently drop a new policy.
        name = out["experiment"]["name"]
        is_d = name == "real_day_night"
        if not is_d or legacy != {"name": "none"} or data.get("augmentation", "none") != "none":
            raise ValueError("Set the policy only in data.augmentation.")
    if "augmentation" not in data and out["experiment"]["name"] not in (
        "baseline_daytime",
        "real_day_night",
    ):
        raise ValueError("Missing data.augmentation for this experiment.")
    data.setdefault("augmentation", "none")
    out["data"] = data
    return out


def check_run(checkpoint, rows, expected_name, *, selected):
    """Reject mixed histories and distinguish a selected checkpoint from the last."""
    if checkpoint["config"]["experiment"]["name"] != expected_name:
        raise ValueError(f"Checkpoint belongs to another experiment: {expected_name}")
    if not rows or [int(r["epoch"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("History must start at epoch 1 with no missing or duplicate epochs.")
    scores = [float(r["night_dev_map"]) for r in rows]
    if not all(0 <= score <= 1 for score in scores):
        raise ValueError("Invalid night development mAP.")
    best = max(scores)
    # list.index keeps the first maximum, matching the trainer's strict > rule.
    epoch = scores.index(best) + 1 if selected else len(rows)
    if int(checkpoint["epoch"]) != epoch or not math.isclose(
        float(checkpoint["best_night_map"]), best, rel_tol=1e-7, abs_tol=1e-8
    ):
        raise ValueError("Checkpoint epoch or best night score disagrees with history.")


def check_resume(saved, current):
    """Permit a longer schedule while protecting the experiment identity."""
    before, after = canonical_config(saved), canonical_config(current)
    if int(after["training"]["epochs"]) < int(before["training"]["epochs"]):
        raise ValueError("The requested schedule is shorter than the saved schedule.")
    for cfg in (before, after):
        cfg["training"] = dict(cfg["training"])
        cfg["training"].pop("epochs")
    if before != after:
        raise ValueError(
            "Resume config differs from the original run. Check the YAML and last.pth."
        )


def result_directory(path, experiments):
    path.mkdir(parents=True, exist_ok=True)
    names = [f"{name}.json" for name in experiments] + ["final_test_summary.csv"]
    if any((path / name).exists() for name in names):
        raise FileExistsError("Preserve existing evaluations. Use --output-dir for a new run.")
    return path
