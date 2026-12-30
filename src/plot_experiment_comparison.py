"""Plot the four recorded BDD100K experiments; no training or inference.

Run from the repository root: python src/plot_experiment_comparison.py
Checks the recorded results and writes new figures to outputs/review/figures/final_analysis/.
"""

from pathlib import Path

import matplotlib

from audit_submission import audit_results, presentation_comparison, read_csv, read_json
from study import FOREGROUND, RUN_LABELS, RUN_NAMES

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "outputs" / "review" / "figures" / "final_analysis"
NAMES = list(RUN_NAMES.values())
LABELS = [RUN_LABELS[name] for name in NAMES]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#7B3294"]
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", "-.", ":"]
CLASSES = FOREGROUND


def load_results():
    """Use the first maximum of night development mAP for every comparison."""
    records = audit_results()
    presentation_comparison(records)
    histories, selected, final = [], [], []
    for name in NAMES:
        rows = read_csv(RESULTS / "training_history" / f"{name}_history.csv")
        epoch = records[name]["selected_epoch"]
        histories.append(rows)
        selected.append(rows[epoch - 1])
        final.append(read_json(RESULTS / "final_test" / f"{name}.json")["final_test"])
    return histories, selected, final


def final_comparison(final):
    """Slide 9. Plot the primary endpoint on the 3,929 real night frames."""
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    scores = [100 * metrics["map"] for metrics in final]
    bars = ax.bar(range(len(scores)), scores, width=0.63, color=COLORS)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10)
    ax.set_xticks(range(len(scores)), LABELS)
    ax.set_ylabel("Night mAP (%)")
    ax.set_title("Final evaluation on 3,929 real night images", loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, 24)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, "final_night_map")


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "savefig.dpi": 350,
        }
    )


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def training_diagnostics(histories, selected):
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.65), sharex=True)
    for i, rows in enumerate(histories):
        e = [int(r["epoch"]) for r in rows]
        kw = {
            "color": COLORS[i],
            "marker": MARKERS[i],
            "linestyle": STYLES[i],
            "lw": 1.35,
            "ms": 3.7,
        }
        axes[0].plot(e, [float(r["train_total_loss"]) for r in rows], label=LABELS[i], **kw)
        axes[1].plot(e, [100 * float(r["night_dev_map"]) for r in rows], **kw)
        best = selected[i]
        # Open circles identify the checkpoint selected by night-development mAP.
        axes[1].scatter(
            int(best["epoch"]),
            100 * float(best["night_dev_map"]),
            s=82,
            facecolors="none",
            edgecolors=COLORS[i],
            linewidths=1.0,
            zorder=5,
        )
    axes[0].set_ylabel("Mean training loss")
    axes[0].set_title("(a) Optimization", loc="left")
    axes[1].set_ylabel("Night dev mAP (%)")
    axes[1].set_title("(b) Checkpoint selection", loc="left")
    axes[1].set_xlabel("Epoch")
    axes[1].set_xticks(range(1, 6))
    axes[1].set_ylim(13, 20.5)
    for ax in axes:
        ax.grid(axis="y", alpha=0.23, linewidth=0.6)
        ax.set_xlim(0.8, 5.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.12, top=0.80, hspace=0.42)
    save(fig, "training_diagnostics")


def domain_gap(selected):
    fig, ax = plt.subplots(figsize=(3.45, 2.28))
    for i, row in enumerate(selected):
        day = 100 * float(row["daytime_dev_map"])
        night = 100 * float(row["night_dev_map"])
        ax.plot([night, day], [i, i], color=COLORS[i], lw=1.8, alpha=0.85)
        ax.scatter(night, i, marker="o", color=COLORS[i], s=33, zorder=3)
        ax.scatter(day, i, marker="s", facecolors="white", edgecolors=COLORS[i], s=33, zorder=3)
        ax.text(day + 0.23, i, f"{day - night:.2f} pp", va="center", fontsize=7.6)
    ax.set_yticks(range(4), ["A", "B", "C", "D"])
    ax.set_ylim(3.4, -0.4)
    ax.set_xlabel("Development mAP (%)")
    ax.set_xlim(13, 28.5)
    ax.set_xticks([15, 20, 25])
    ax.grid(axis="x", alpha=0.22)
    ax.scatter([], [], marker="o", color=".25", label="Night")
    ax.scatter([], [], marker="s", facecolors="white", edgecolors=".25", label="Day")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout(pad=0.5)
    save(fig, "domain_gap_selected")


def size_performance(final):
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    x = np.arange(3)
    w = 0.19
    for i, m in enumerate(final):
        ax.bar(
            x + (i - 1.5) * w,
            [100 * float(m[k]) for k in ("map_small", "map_medium", "map_large")],
            w,
            label=LABELS[i],
            color=COLORS[i],
            edgecolor="white",
            linewidth=0.35,
        )
    ax.set_xticks(x, ["Small", "Medium", "Large"])
    ax.set_ylabel("Final night mAP (%)")
    ax.set_ylim(0, 40)
    ax.grid(axis="y", alpha=0.23, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, columnspacing=0.7
    )
    fig.tight_layout(pad=0.5)
    save(fig, "final_map_by_size")


def class_performance(final):
    matrix = np.array([[100 * float(m["per_class"][c]["map"]) for m in final] for c in CLASSES])
    # COCO uses negative AP for unavailable classes. Keep those distinct from zero.
    invalid = matrix < 0
    data = np.ma.masked_where(invalid, matrix)
    fig, ax = plt.subplots(figsize=(3.45, 3.15))
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=max(40, float(data.max())), aspect="auto")
    ax.set_xticks(range(4), ["A", "B", "C", "D"])
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(4):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                "N/A" if invalid[i, j] else f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if value > 0.58 * image.norm.vmax else "#17212b",
            )
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.65)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(image, ax=ax, fraction=0.055, pad=0.035)
    cb.set_label("Final night AP (%)", fontsize=8)
    fig.tight_layout(pad=0.45)
    save(fig, "final_ap_by_class")


def main():
    histories, selected, final = load_results()
    style()
    training_diagnostics(histories, selected)
    domain_gap(selected)
    size_performance(final)
    class_performance(final)
    final_comparison(final)
    print(
        "Experiment | best epoch | day dev | night dev | gap (pp) | final night | change vs A (pp)"
    )
    baseline = float(final[0]["map"])
    for label, row, metrics in zip(LABELS, selected, final):
        day, night = float(row["daytime_dev_map"]), float(row["night_dev_map"])
        print(
            f"{label:18s} {int(row['epoch']):2d} {100 * day:8.2f}% {100 * night:8.2f}% "
            f"{100 * (day - night):8.2f} {100 * float(metrics['map']):8.2f}% {100 * (float(metrics['map']) - baseline):+8.2f}"
        )
    print(f"Created five PDF and five PNG figures in {OUT}")


if __name__ == "__main__":
    main()
