"""Prespecified follow-up experiments. Does not overwrite historical outputs.

Run from repository root. See docs/reproducibility/extended_study.md.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from experiment_checks import canonical_config, check_run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/extended_study"
SEEDS = (42, 43, 44, 45, 46)
BASE = {"A": "baseline", "B": "simple_lowlight", "C": "realistic_lowlight",
        "D": "real_day_night"}
# Separate the additional matched-range controls from the original 55-run plan.
CONTROLS = {"C_no_color": "composite_without_color", "B_c_b": "simple_c_brightness",
            "B_c_gamma": "simple_c_gamma", "B_c_both": "simple_c_ranges"}
GROUPS = {"primary": tuple(BASE), "ablation": ("C_no_noise", "C_no_blur", "C_no_glare"),
          "architecture": tuple("mobile_" + x for x in BASE), "controls": tuple(CONTROLS)}
ABLATION = {"C_no_noise": "composite_without_noise",
            "C_no_blur": "composite_without_blur",
            "C_no_glare": "composite_without_glare"}
FINAL = ROOT / "outputs/metrics/official_val_night_FINAL_TEST.csv"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def config_for(variant, seed):
    import yaml
    if variant in CONTROLS:
        base = variant[0]
    else:
        base = "C" if variant in ABLATION else variant.removeprefix("mobile_")
    path = ROOT / "configs" / (BASE[base] + ".yaml")
    config = canonical_config(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    key = f"{variant}_seed{seed}"
    config["seed"] = seed
    config["experiment"]["name"] = key
    config["model"]["architecture"] = ("mobilenet_v3_fpn" if variant.startswith("mobile_") else "resnet50_fpn")
    policies = {**ABLATION, **CONTROLS}
    config["data"]["augmentation"] = policies.get(variant, config["data"]["augmentation"])
    config["output"]["directory"] = f"outputs/extended_study/runs/{key}"
    return config


def run_dir(variant, seed):
    return OUT / "runs" / f"{variant}_seed{seed}"


def prepare(variant, seed):
    import yaml
    config = config_for(variant, seed)
    path = OUT / "configs" / (config["experiment"]["name"] + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if canonical_config(yaml.safe_load(path.read_text(encoding="utf-8"))) != config:
            raise RuntimeError(f"Configuration changed: {path}. Preserve the old run first.")
    else:
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def best_epoch(directory):
    with (directory / "history.csv").open(newline="", encoding="utf-8-sig") as f:
        history = list(csv.DictReader(f))
    if [int(row["epoch"]) for row in history] != list(range(1, 6)):
        raise RuntimeError(f"Incomplete or invalid five-epoch history: {directory}")
    if not all(0 <= float(row["night_dev_map"]) <= 1 for row in history):
        raise RuntimeError(f"Nonfinite metric: {directory}")
    return max(history, key=lambda row: float(row["night_dev_map"]))


def train_run(variant, seed, resume=False):
    path = prepare(variant, seed)
    directory = run_dir(variant, seed)
    cmd = [sys.executable, str(ROOT / "src/train.py"), "--config", str(path)]
    if directory.exists() and any(directory.iterdir()):
        with (directory / "history.csv").open(newline="", encoding="utf-8-sig") as f:
            history = list(csv.DictReader(f))
        if resume and 0 < len(history) < 5 and not (directory / "final.json").exists():
            # train.py will verify both saved checkpoints against the incomplete history.
            cmd.extend(["--resume", str(directory / "last.pth")])
            subprocess.run(cmd, cwd=ROOT, check=True)
            best_epoch(directory)
            return
        best_epoch(directory)
        if not (directory / "best_night_map.pth").is_file():
            raise RuntimeError(f"Missing selected checkpoint: {directory}")
        print(f"Completed history exists; not overwriting {directory}")
        return
    subprocess.run(cmd, cwd=ROOT, check=True)
    best_epoch(directory)


def evaluate_run(variant, seed):
    import torch
    from train import create_loader
    from model import build_model
    from evaluate import evaluate_detector
    directory = run_dir(variant, seed)
    best = best_epoch(directory)
    path = directory / "best_night_map.pth"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the original experimental protocol.")
    config = config_for(variant, seed)
    output = directory / "final.json"
    provenance = {"checkpoint_sha256": sha(path), "manifest_sha256": sha(FINAL),
                  "config": config, "selected_epoch": int(best["epoch"])}
    if output.exists():
        old = read_json(output)
        old["config"] = canonical_config(old["config"])
        if (all(old[k] == v for k, v in provenance.items())
                and old["variant"] == variant and old["seed"] == seed
                and old["metrics"]["num_images"] == 3929 and 0 <= old["metrics"]["map"] <= 1):
            print(f"Existing evaluated run: {directory}")
            return
        raise RuntimeError(f"Evaluation provenance changed: {output}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with (directory / "history.csv").open(newline="", encoding="utf-8-sig") as f:
        check_run(checkpoint, list(csv.DictReader(f)), config["experiment"]["name"], selected=True)
    if canonical_config(checkpoint["config"]) != config or int(checkpoint["epoch"]) != int(best["epoch"]):
        raise RuntimeError(f"Checkpoint/config/selection mismatch: {path}")
    if not math.isclose(float(checkpoint["best_night_map"]), float(best["night_dev_map"]), rel_tol=1e-6):
        raise RuntimeError(f"Checkpoint score mismatch: {path}")
    device = torch.device("cuda")
    _, loader = create_loader(FINAL, ROOT / config["data"]["root"],
        config["evaluation"]["batch_size"], config["evaluation"]["num_workers"], False, seed)
    model = build_model(**config["model"])
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.roi_heads.score_thresh = config["evaluation"]["score_threshold"]
    model.to(device)
    metrics = evaluate_detector(model, loader, device, f"Follow-up reused night set: {variant}, seed {seed}")
    if metrics["num_images"] != 3929 or not 0 <= metrics["map"] <= 1:
        raise RuntimeError("Unexpected evaluation size or metric")
    dump(output, dict(provenance, variant=variant, seed=seed, metrics=metrics))
    del model, loader
    torch.cuda.empty_cache()


def interval(values):
    """Two-sided 95% Student t interval for exactly five independent seed runs."""
    if len(values) != len(SEEDS) or not all(math.isfinite(v) for v in values):
        raise ValueError("Five finite scores are required")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.7764451051977987 * sd / math.sqrt(len(values))  # t(0.975, df=4)
    return {"n": len(values), "mean": mean, "sd": sd, "lower": mean-half, "upper": mean+half}


def summarize():
    variants = [v for group in GROUPS.values() for v in group]
    values, pending = {}, {}
    for variant in variants:
        scores = {}
        for seed in SEEDS:
            directory = run_dir(variant, seed)
            path = directory / "final.json"
            if not path.is_file():
                continue
            result = read_json(path)
            best = best_epoch(directory)
            if (result["seed"] != seed or result["variant"] != variant
                or canonical_config(result["config"]) != config_for(variant, seed)
                or result["selected_epoch"] != int(best["epoch"])
                or result["manifest_sha256"] != sha(FINAL)
                or result["checkpoint_sha256"] != sha(directory / "best_night_map.pth")
                or result["metrics"]["num_images"] != 3929):
                raise RuntimeError(f"Invalid evaluation provenance: {path}")
            score = 100.0 * float(result["metrics"]["map"])
            if not 0 <= score <= 100:
                raise RuntimeError(f"Invalid score: {path}")
            scores[seed] = score
        if len(scores) == len(SEEDS):
            values[variant] = scores
        else:
            pending[variant] = [seed for seed in SEEDS if seed not in scores]
    estimates = {v: interval(list(scores.values())) for v, scores in values.items()}
    comparisons = [(v, "A") for v in ("B", "C", "D")]
    comparisons += [(v, "C") for v in ABLATION]
    comparisons += [("C_no_color", "C"), ("B_c_b", "B"), ("B_c_gamma", "B"),
                    ("B_c_both", "B"), ("C", "B_c_both")]
    comparisons += [("mobile_"+v, v) for v in BASE]
    comparisons += [("mobile_"+v, "mobile_A") for v in ("B", "C", "D")]
    paired = {f"{a} minus {b}": interval([values[a][s]-values[b][s] for s in SEEDS])
              for a,b in comparisons if a in values and b in values}
    dump(OUT / "summary.json", {"scope": "fixed reused final-night set, training-seed variability",
        "seeds": SEEDS, "unit": "percentage points / percent mAP", "complete": estimates,
        "paired_differences": paired, "pending_seeds": pending})
    # Generate only real, complete rows. Keep this optional appendix local until reviewed.
    rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r"Variant & Mean & SD & Lower & Upper\\", r"\midrule"]
    for variant, stats in estimates.items():
        name = variant.replace("_", r"\_")
        rows.append(f"{name} & {stats['mean']:.2f} & {stats['sd']:.2f} & "
                    f"{stats['lower']:.2f} & {stats['upper']:.2f}" + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    appendix = [r"\section{Recorded follow-up results}",
        "The table reports five-run means, sample standard deviations and two-sided 95\\% "
        "t intervals (percentage units) on the reused final-night set. "
        "These intervals describe training-seed variability conditional on the fixed data; "
        "they do not quantify uncertainty across independent driving datasets."]
    if estimates:
        appendix += [r"\begin{center}", *rows, r"\end{center}"]
    else:
        appendix.append("No five-seed configuration is complete; no interval is reported.")
    if paired:
        appendix += [r"\paragraph{Paired differences.}",
                     "Differences compare matched seeds on the fixed evaluation set (percentage points)."]
        for name, stats in paired.items():
            appendix.append(name.replace("_", r"\_") + f": {stats['mean']:.2f}, "
                f"95\\% interval [{stats['lower']:.2f}, {stats['upper']:.2f}]." + r"\par")
    appendix.append(f"Complete configurations: {len(estimates)}/{len(variants)}. "
                    "Incomplete groups are not used to calculate intervals.")
    targets_path = OUT / "retained_targets.json"
    if targets_path.is_file():
        counts = read_json(targets_path)
        appendix += [r"\subsection{Measured retained-target counts}",
                     r"\begin{center}", r"\begin{tabular}{lrrr}", r"\toprule",
                     r"Manifest & Raw boxes & Retained & Mean retained\\", r"\midrule"]
        for key, label in (("daytime_train", "Daytime"), ("real_day_night_train", "Mixed")):
            item = counts[key]
            if item["manifest_sha256"] != sha(ROOT / "outputs/metrics" / (key+".csv")):
                raise RuntimeError("Retained-target manifest changed")
            retained = item["retained_loader_targets"]
            if (item["images"] != 33120 or retained != sum(item["class_counts"].values())
                    or not 0 <= retained <= item["raw_manifest_entries"]):
                raise RuntimeError("Invalid retained-target counts")
            appendix.append(f"{label} & {item['raw_manifest_entries']:,} & {retained:,} & "
                            f"{item['mean_retained_per_image']:.2f}" + r"\\")
        appendix += [r"\bottomrule", r"\end{tabular}", r"\end{center}",
            "These are actual dataset-loader targets, not the number of proposals sampled internally by the detector."]
    errors_path = OUT / "prediction_errors/audit.json"
    if errors_path.is_file():
        errors = read_json(errors_path)
        if errors["manifest_sha256"] != sha(ROOT / "outputs/metrics/night_dev.csv"):
            raise RuntimeError("Diagnostic manifest changed")
        if errors["confidence"] != 0.50 or errors["iou"] != 0.50 or len(errors["figures"]) != 8:
            raise RuntimeError("Unexpected qualitative diagnostic protocol")
        # A fixed example rather than a hand-picked success/failure. Include after inspection.
        figure = errors["figures"][0]
        if not (errors_path.parent / figure).is_file():
            raise RuntimeError("Missing qualitative diagnostic figure")
        rel = "figures/extended/" + figure
        appendix += [r"\subsection{Qualitative diagnostic}",
            "Eight fixed night-development images were evaluated with the historical selected models. "
            "The first selected image is shown when its inspected figure is copied to the report folder. "
            "These illustrative matches are not representative error-rate estimates.",
            r"\IfFileExists{" + rel + r"}{\begin{center}\includegraphics[width=0.9\linewidth]{"
            + rel + r"}\captionof{figure}{Fixed night-development example: blue matched predictions, "
            + r"red false positives, dashed orange missed targets.}\end{center}}{}"]
    if estimates:
        print("Complete five-seed results:", ", ".join(estimates))
    print("Pending configurations:", len(pending))
    (OUT / "extended_results.tex").write_text("\n".join(appendix)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "summarize"))
    parser.add_argument("--group", choices=tuple(GROUPS), default="primary")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--resume-incomplete", action="store_true",
                        help="Continue only verified partial runs. Stochastic draws can change.")
    args = parser.parse_args()
    if args.resume_incomplete and args.action != "train":
        parser.error("--resume-incomplete applies to training only")
    if args.action == "summarize":
        summarize()
        return
    seeds = tuple(dict.fromkeys(args.seed or SEEDS))
    fn = {"prepare": prepare, "train": train_run, "evaluate": evaluate_run}[args.action]
    for variant in GROUPS[args.group]:
        for seed in seeds:
            print(variant, seed, flush=True)
            if args.resume_incomplete:
                fn(variant, seed, resume=True)
            else:
                fn(variant, seed)


if __name__ == "__main__":
    main()
