"""Read-only local audit of the four original selected checkpoints.

No training, inference, metric recomputation, or changes to result files.
Verifies the checkpoint manifest and available Git metadata, recorded checkpoint
selection, saved configuration, finite model tensors and strict model loading.
Run from the repository root with its original Python environment.
"""

import math
import subprocess
from pathlib import Path
from shutil import which

import torch
import yaml

from audit_submission import check_checkpoint_files, read_csv, read_json, require
from experiment_checks import canonical_config
from model import build_model
from study import CONFIG_FILES

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_COMMIT = "393b20b875d5360dfe64eab44edf875cca0f9a18"
EXPERIMENTS = tuple(CONFIG_FILES.items())


def compare_saved_config(name, saved, current):
    """Check historical metadata while preserving the original A and D defaults."""
    if saved == current:
        return "EXACT MATCH"
    if name in {"baseline_daytime", "real_day_night"} and canonical_config(
        saved
    ) == canonical_config(current):
        return "EQUIVALENT (historical no-augmentation configuration)"
    raise ValueError(f"Saved configuration mismatch: {name}")


def verify_lfs(path, actual_hash):
    # Read the original Git blob, which contains the LFS pointer, not weights.
    relative = path.relative_to(ROOT).as_posix()
    pointer = subprocess.check_output(
        ["git", "show", f"{ORIGINAL_COMMIT}:{relative}"],
        cwd=ROOT,
        text=True,
    )
    lines = pointer.splitlines()
    require(
        lines[0] == "version https://git-lfs.github.com/spec/v1",
        f"Original Git blob is not an LFS pointer: {relative}",
    )
    expected_hash = next(
        line.split("sha256:", 1)[1] for line in lines if line.startswith("oid sha256:")
    )
    expected_size = int(next(line.split(" ", 1)[1] for line in lines if line.startswith("size ")))
    require(path.is_file(), f"Checkpoint missing: {relative}")
    actual_size = path.stat().st_size
    require(
        actual_size == expected_size,
        f"Size mismatch: {relative} ({actual_size} vs {expected_size} bytes)",
    )
    require(actual_hash == expected_hash, f"SHA-256 mismatch: {relative}")


def main():
    summary = {
        r["experiment"]: r
        for r in read_csv(ROOT / "results" / "final_test" / "final_test_summary.csv")
    }
    require(
        set(summary) == {name for name, _ in EXPERIMENTS},
        "Unexpected experiment names in final summary.",
    )
    print("READ-ONLY CHECKPOINT AUDIT (CPU)")
    print("PyTorch:", torch.__version__)
    # Reject pointers or corrupt files before constructing a network or fetching weights.
    manifest = read_json(ROOT / "docs/reproducibility/checkpoint_manifest.json")
    verified = {item["path"]: item["sha256"] for item in check_checkpoint_files(manifest)}
    # Full clones also let us compare the original training commit to the manifest.
    history_available = (
        which("git") is not None
        and (ROOT / ".git").exists()
        and subprocess.run(
            ["git", "cat-file", "-e", ORIGINAL_COMMIT + "^{commit}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    if not history_available:
        print("Original Git commit unavailable. Using the recorded checkpoint manifest.")
    model = build_model(num_classes=11, min_size=640, max_size=1024)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {total:,} parameters, {trainable:,} trainable")
    for name, config_file in EXPERIMENTS:
        path = ROOT / "outputs" / "experiments" / name / "best_night_map.pth"
        print(f"\n{name}")
        sha, size = verified[path.relative_to(ROOT).as_posix()], path.stat().st_size
        if history_available:
            verify_lfs(path, sha)
        print(f"  LFS SHA-256: {sha}")
        print(f"  File size: {size:,} bytes")
        rows = read_csv(ROOT / "results" / "training_history" / f"{name}_history.csv")
        require([int(r["epoch"]) for r in rows] == list(range(1, 6)), f"Unexpected epochs: {name}")
        # Strict greater-than selection in train.py retains the first maximum.
        best = max(rows, key=lambda row: float(row["night_dev_map"]))
        record = summary[name]
        # Restricted loader: do not fall back to weights_only=False.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        for key in (
            "epoch",
            "best_night_map",
            "config",
            "model_state_dict",
            "optimizer_state_dict",
            "scaler_state_dict",
        ):
            require(key in checkpoint, f"Missing checkpoint field: {name}/{key}")
        epoch = int(checkpoint["epoch"])
        score = float(checkpoint["best_night_map"])
        require(
            epoch == int(best["epoch"]) == int(record["selected_epoch"]),
            f"Selected epoch mismatch: {name}",
        )
        require(
            math.isclose(score, float(best["night_dev_map"]), rel_tol=1e-7, abs_tol=1e-8)
            and math.isclose(score, float(record["night_dev_map"]), rel_tol=1e-7, abs_tol=1e-8),
            f"Selected development mAP mismatch: {name}",
        )
        with (ROOT / "configs" / config_file).open(encoding="utf-8-sig") as stream:
            config = yaml.safe_load(stream)
        config_status = compare_saved_config(name, checkpoint["config"], config)
        # Check tensor validity without a forward pass or parameter update.
        state = checkpoint["model_state_dict"]
        for key, tensor in state.items():
            require(isinstance(tensor, torch.Tensor), f"Unexpected state value: {key}")
            if torch.is_floating_point(tensor) or torch.is_complex(tensor):
                require(bool(torch.isfinite(tensor).all()), f"Non-finite tensor: {name}/{key}")
        model.load_state_dict(state, strict=True)
        print(f"  Selected epoch: {epoch}")
        print(f"  Recorded night development mAP (IoU 0.50-0.95): {100 * score:.2f}%")
        print(f"  Saved configuration: {config_status}")
        print("  Model tensors: FINITE; strict state_dict load: PASS")
        print("  Checkpoint: PASS")
        del state, checkpoint
    print("\nAll four selected checkpoints passed the local audit.")
    print(
        "Recorded mAP was checked against metadata; no inference or new evaluation was performed."
    )


if __name__ == "__main__":
    main()
