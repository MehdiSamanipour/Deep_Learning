"""Count actual loader targets and produce fixed-sample visual diagnostics.

No command modifies any original metric, checkpoint, figure or manifest.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

from extended_study import ROOT, OUT, dump, sha


def target_audit():
    from PIL import Image
    from dataset import BDD100KDetectionDataset, ID_TO_CLASS
    data = ROOT / "data/bdd100k"
    output = {}
    expected_counts = {"daytime_train": (33120, 658455), "real_day_night_train": (33120, 599957),
                       "official_val_night_FINAL_TEST": (3929, 64973)}
    for name, (images, expected) in expected_counts.items():
        path = ROOT / "outputs/metrics" / f"{name}.csv"
        ds = BDD100KDetectionDataset(path, data, transform=None)
        counts = Counter()
        noncrowd = Counter()
        raw = valid = crowd = empty = 0
        for i, row in enumerate(ds.samples.itertuples(index=False)):
            annotation = ds._load_annotation(row.split, row.name)
            with Image.open(data / "images/100k" / row.split / f"{row.name}.jpg") as image:
                width, height = image.size
            target = ds._build_target(annotation, width, height, i)
            labels = target["labels"].tolist()
            raw_count = sum(obj.get("box2d") is not None
                            for frame in annotation.get("frames", [])
                            for obj in frame.get("objects", []))
            if raw_count != int(row.num_objects):
                raise RuntimeError(f"Annotation and manifest disagree: {row.split}/{row.name}")
            raw += raw_count
            valid += len(labels)
            crowd += int(target["iscrowd"].sum().item())
            empty += int(not labels)
            counts.update(ID_TO_CLASS[label] for label in labels)
            noncrowd.update(ID_TO_CLASS[label] for label, flag in zip(labels, target["iscrowd"].tolist())
                            if not flag)
            if (i + 1) % 5000 == 0:
                print(name, i + 1, "/", len(ds), flush=True)
        if len(ds) != images:
            raise RuntimeError(f"Unexpected image count in {name}")
        if raw != expected:
            raise RuntimeError("Raw manifest annotation count changed")
        output[name] = {"images": len(ds), "manifest_sha256": sha(path),
            "raw_manifest_entries": raw, "retained_loader_targets": valid,
            "noncrowd_class_counts": dict(sorted(noncrowd.items())),
            "crowd_targets": crowd, "images_without_targets": empty,
            "mean_retained_per_image": valid / len(ds), "class_counts": dict(sorted(counts.items()))}
    dump(OUT / "retained_targets.json", output)
    print("Wrote", OUT / "retained_targets.json")


def intensity_audit():
    """Compare mean RGB intensities on fixed training examples, before detector resizing."""
    import torch
    from torchvision.transforms.functional import to_tensor
    from augmentations import SimpleLowLightAugmentation, RealisticLowLightAugmentation
    from dataset import BDD100KDetectionDataset

    random.seed(42)
    torch.manual_seed(42)
    # Force each policy on to inspect transformed examples separately from the 20% bypass.
    transforms = {"B": SimpleLowLightAugmentation(probability=1.0),
                  "C": RealisticLowLightAugmentation(probability=1.0)}
    values = {k: [] for k in ("day", "B", "C", "night")}
    sample = {}
    hashes = {}
    for domain, stem in (("day", "daytime_train"), ("night", "night_train")):
        path = ROOT / "outputs/metrics" / f"{stem}.csv"
        hashes[stem] = sha(path)
        ds = BDD100KDetectionDataset(path, ROOT / "data/bdd100k", transform=None)
        subset = random.Random(42).sample(range(len(ds)), 256)
        sample[domain] = []
        for i in subset:
            row = ds.samples.iloc[i]
            sample[domain].append(str(row["name"]))
            image = ds._load_image(row["split"], row["name"])
            values[domain].append(float(to_tensor(image).mean()))
            if domain == "day":
                for key, transform in transforms.items():
                    tensor, _ = transform(image.copy(), {})
                    values[key].append(float(tensor.mean()))
    dump(OUT / "training_intensity.json", {"values": values, "seed": 42, "forced": True,
         "images": sample, "manifest_sha256": hashes,
         "measure": "Mean of all normalized RGB values in each image before detector resizing"})
    print("Wrote", OUT / "training_intensity.json")


def match_boxes(pred, target, confidence=0.50, iou_threshold=0.50):
    """Class-aware greedy one-to-one diagnostic, not COCO's full matching algorithm."""
    import torch
    from torchvision.ops import box_iou
    keep = torch.where(pred["scores"] >= confidence)[0]
    keep = keep[torch.argsort(pred["scores"][keep], descending=True)]
    ious = box_iou(pred["boxes"][keep], target["boxes"])
    matched = set()
    outcomes = []
    for row, index in enumerate(keep.tolist()):
        candidates = [j for j in range(len(target["labels"]))
                      if j not in matched and int(target["labels"][j]) == int(pred["labels"][index])
                      and float(ious[row,j]) >= iou_threshold]
        if candidates:
            matched.add(max(candidates, key=lambda j: float(ious[row,j])))
            outcomes.append((index, "TP"))
        else:
            outcomes.append((index, "FP"))
    return outcomes, [j for j in range(len(target["labels"])) if j not in matched]


def visualize():
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from dataset import BDD100KDetectionDataset, ID_TO_CLASS
    from final_evaluate import EXPERIMENTS, load_selected_model
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; the original checkpoints and raw dataset must be available.")
    path = ROOT / "outputs/metrics/night_dev.csv"
    ds = BDD100KDetectionDataset(path, ROOT / "data/bdd100k", transform=None)
    selected = []
    for index in random.Random(42).sample(range(len(ds)), len(ds)):
        image, target = ds[index]
        # Exclude crowd annotations for this simplified diagnostic matching.
        if not bool(target["iscrowd"].any()):
            selected.append((index, image, target))
        if len(selected) == 8:
            break
    if len(selected) != 8:
        raise RuntimeError("Fewer than eight eligible development images")
    # Reject LFS pointers and substituted weights before deserialisation.
    from audit_submission import check_checkpoint_files, read_json
    check_checkpoint_files(read_json(ROOT / "docs/reproducibility/checkpoint_manifest.json"))
    device = torch.device("cuda")
    predictions = {}
    checkpoint_info = {}
    for name, checkpoint in EXPERIMENTS.items():
        model, epoch, score = load_selected_model(checkpoint, device, expected_name=name)
        checkpoint_info[name] = {"sha256": sha(checkpoint), "epoch": epoch}
        with torch.inference_mode():
            for index, image, target in selected:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    pred = model([image.to(device)])[0]
                predictions[name, index] = {k: v.cpu() for k,v in pred.items()}
        del model
        torch.cuda.empty_cache()
    folder = OUT / "prediction_errors"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for index, image, target in selected:
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
        for ax, name in zip(axes.flat, EXPERIMENTS):
            ax.imshow(image.permute(1,2,0).numpy())
            pred = predictions[name, index]
            matches, misses = match_boxes(pred, target)
            def box(coords, color, label, style="-"):
                x1,y1,x2,y2 = map(float, coords.tolist())
                ax.add_patch(Rectangle((x1,y1), x2-x1, y2-y1, fill=False,
                                       edgecolor=color, linewidth=1.5, linestyle=style))
                ax.text(x1,y1, label, fontsize=6, color="white",
                        bbox={"facecolor": color, "alpha": .85, "pad": 1})
            for j,status in matches:
                box(pred["boxes"][j], "#1686bb" if status=="TP" else "#c42128",
                    f"{status} {ID_TO_CLASS.get(int(pred['labels'][j]), 'unknown')} {float(pred['scores'][j]):.2f}")
            for j in misses:
                box(target["boxes"][j], "#e78a13", f"FN {ID_TO_CLASS[int(target['labels'][j])]}", "--")
            tp = sum(status=="TP" for _,status in matches)
            fp = len(matches)-tp
            ax.set_title(f"{name}: TP={tp}, FP={fp}, FN={len(misses)}")
            ax.axis("off")
            records.append({"image": str(ds.samples.iloc[index]["name"]),
                "model": name, "tp": tp, "fp": fp, "fn": len(misses)})
        fig.suptitle("Night development | IoU 0.50, score >= 0.50 | blue TP, red FP, orange missed GT")
        fig.savefig(folder / f"night_dev_{index:04d}.png", dpi=160)
        plt.close(fig)
    dump(folder / "audit.json", {"scope": "eight fixed non-crowd night-development images; illustrative only",
        "manifest_sha256": sha(path), "selection_seed": 42, "iou": .50, "confidence": .50,
        "checkpoints": checkpoint_info, "records": records,
        "figure_hashes": {file.name: sha(file) for file in
                          (folder / f"night_dev_{idx:04d}.png" for idx, _, _ in selected)},
        "figures": [f"night_dev_{index:04d}.png" for index, _, _ in selected]})
    print("Wrote", folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("targets", "visualize", "intensity"))
    action = p.parse_args().action
    {"targets": target_audit, "visualize": visualize, "intensity": intensity_audit}[action]()
