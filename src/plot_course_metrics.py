"""Local plots using the mAP@0.50 terminology of Week5_CNN2_upload.pptx.

Course basis: CNN2 (IoU, AP, mAP@0.50); D2L 3.6.3-3.6.4 (model selection).
Read the original CSV/JSON only. Never change selection or train again.
The original selection uses mAP over IoU 0.50:0.95, not mAP@0.50.
"""
from pathlib import Path
import numpy as np
from plot_experiment_comparison import (
    load_results, style, COLORS, MARKERS, STYLES, LABELS, plt,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "figures" / "course_review"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.07)
        print(f"Saved {path.relative_to(ROOT)}")
    plt.close(fig)


def training_diagnostics(histories, selected):
    fig, axes = plt.subplots(2, 1, figsize=(3.7, 4.25), sharex=True)
    for i, rows in enumerate(histories):
        epochs = [int(r["epoch"]) for r in rows]
        options = dict(color=COLORS[i], marker=MARKERS[i],
                       linestyle=STYLES[i], lw=1.3, ms=3.5)
        axes[0].plot(epochs, [float(r["train_total_loss"]) for r in rows],
                     label=LABELS[i], **options)
        axes[1].plot(epochs, [100 * float(r["night_dev_ap50"]) for r in rows],
                     **options)
        # Mark the ORIGINAL chosen epoch, not the maximum of the AP50 curve.
        chosen = selected[i]
        axes[1].scatter(int(chosen["epoch"]),
                        100 * float(chosen["night_dev_ap50"]),
                        s=75, facecolors="none", edgecolors=COLORS[i],
                        linewidths=1.0, zorder=5)
    axes[0].set_title("(a) Training loss", loc="left")
    axes[0].set_ylabel("Mean training loss")
    axes[1].set_title("(b) Night development performance", loc="left")
    axes[1].set_ylabel("mAP@0.50 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_xticks(range(1, 6))
    for ax in axes:
        ax.grid(axis="y", alpha=0.23)
        ax.set_xlim(0.8, 5.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16,
                        top=0.81, hspace=0.42)
    fig.text(0.5, 0.025, "Open circles: original checkpoints selected\n"
             "using mAP at IoU 0.50-0.95, not mAP@0.50.",
             ha="center", va="bottom", fontsize=7.3)
    save(fig, "course_training_diagnostics")


def selected_performance(selected, final):
    # All AP50 values are read from the original records at the fixed epochs.
    fig, axes = plt.subplots(2, 1, figsize=(3.7, 4.4))
    x = np.arange(len(LABELS))
    day = [100 * float(r["daytime_dev_ap50"]) for r in selected]
    night = [100 * float(r["night_dev_ap50"]) for r in selected]
    test = [100 * float(m["map_50"]) for m in final]
    w = 0.32
    axes[0].bar(x - w/2, day, w, color="#0072B2", label="Day development")
    axes[0].bar(x + w/2, night, w, color="#D55E00", label="Night development")
    axes[0].set_title("(a) Development performance", loc="left")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0),
                   ncol=2, frameon=False, fontsize=7.2)
    bars = axes[1].bar(x, test, width=0.58, color=COLORS)
    axes[1].bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5)
    axes[1].set_title("(b) Final night test performance", loc="left")
    for ax in axes:
        ax.set_ylabel("mAP@0.50 (%)")
        ax.set_xticks(x, ["A", "B", "C", "D"])
        ax.set_xlabel("Experiment")
        ax.set_ylim(0, 60)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.23)
    fig.tight_layout(pad=0.8)
    save(fig, "course_selected_performance")


def main():
    histories, selected, final = load_results()
    # Validate that the selected development AP50 values exist in the source.
    for rows in histories:
        for r in rows:
            for field in ("night_dev_ap50", "daytime_dev_ap50"):
                if not 0 <= float(r[field]) <= 1:
                    raise ValueError(f"Invalid {field}: {r[field]}")
    style()
    training_diagnostics(histories, selected)
    selected_performance(selected, final)
    print("Selected epoch | Day dev mAP@0.50 | Night dev mAP@0.50 | Final night mAP@0.50")
    for label, row, metrics in zip(LABELS, selected, final):
        print(f'{label:18s} {int(row["epoch"]):2d} '
              f'{100*float(row["daytime_dev_ap50"]):7.2f}% '
              f'{100*float(row["night_dev_ap50"]):7.2f}% '
              f'{100*float(metrics["map_50"]):7.2f}%')
    print("Original records and checkpoint selection unchanged.")


if __name__ == "__main__":
    main()
