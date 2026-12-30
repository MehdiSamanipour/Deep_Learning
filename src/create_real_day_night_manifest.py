"""Slide 4. Sample D without replacement from the two training pools."""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRICS = PROJECT_ROOT / "outputs" / "metrics"
REBUILT = PROJECT_ROOT / "outputs" / "review" / "metrics"
OUTPUT_MANIFEST = REBUILT / "real_day_night_train.csv"

SEED = 42

TOTAL_SAMPLES = 33120
DAY_SAMPLES = TOTAL_SAMPLES // 2
NIGHT_SAMPLES = TOTAL_SAMPLES - DAY_SAMPLES


def make_mix(daytime, night):
    """Preserve the exact random draws and row order of experiment D."""
    for pool, domain in ((daytime, "daytime"), (night, "night")):
        if (
            not pool["split"].eq("train").all()
            or not pool["timeofday"].eq(domain).all()
            or pool["name"].duplicated().any()
        ):
            raise ValueError(f"Expected unique {domain} frames from the training split.")
    if set(daytime["name"]) & set(night["name"]):
        raise ValueError("The daytime and night training pools overlap.")

    if len(daytime) < DAY_SAMPLES:
        raise RuntimeError("Not enough daytime samples.")

    if len(night) < NIGHT_SAMPLES:
        raise RuntimeError("Not enough night samples.")

    daytime_sample = daytime.sample(
        n=DAY_SAMPLES,
        random_state=SEED,
    ).copy()

    night_sample = night.sample(
        n=NIGHT_SAMPLES,
        random_state=SEED,
    ).copy()

    combined = pd.concat(
        [
            daytime_sample,
            night_sample,
        ],
        ignore_index=True,
    )

    combined = combined.sample(
        frac=1.0,
        random_state=SEED,
    ).reset_index(drop=True)

    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuilt", action="store_true", help="Use the pools from analyze_bdd100k.py."
    )
    source = REBUILT if parser.parse_args().rebuilt else METRICS
    combined = make_mix(
        pd.read_csv(source / "daytime_train.csv"), pd.read_csv(source / "night_train.csv")
    )
    OUTPUT_MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        OUTPUT_MANIFEST,
        index=False,
    )

    print("=" * 70)
    print("REAL DAY + NIGHT TRAINING MANIFEST")
    print("=" * 70)

    print()
    print(f"Daytime samples: {DAY_SAMPLES:,}")

    print(f"Night samples:   {NIGHT_SAMPLES:,}")

    print(f"Total samples:   {len(combined):,}")

    print()
    print("Time-of-day distribution:")

    print(combined["timeofday"].value_counts())

    print()
    print("Saved to:")

    print(OUTPUT_MANIFEST)


if __name__ == "__main__":
    main()
