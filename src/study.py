"""Names shared by the four recorded BDD100K runs, plots and audits."""

# Keep the keys in the saved checkpoints and CSVs. C is a synthetic policy.
RUN_NAMES = {
    "A": "baseline_daytime",
    "B": "simple_lowlight",
    "C": "realistic_lowlight",
    "D": "real_day_night",
}
CONFIG_FILES = {
    name: ("baseline" if tag == "A" else name) + ".yaml" for tag, name in RUN_NAMES.items()
}
RUN_LABELS = {
    "baseline_daytime": "A: Baseline",
    "simple_lowlight": "B: Simple",
    "realistic_lowlight": "C: Composite",
    "real_day_night": "D: Real day/night",
}
# The order defines our mapping from BDD100K categories to IDs 1-10. ID 0 is background.
FOREGROUND = (
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motor",
    "bike",
    "traffic light",
    "traffic sign",
)
