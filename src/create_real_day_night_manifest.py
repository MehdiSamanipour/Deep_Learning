from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DAYTIME_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "daytime_train.csv"
)

NIGHT_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "night_train.csv"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "real_day_night_train.csv"
)

SEED = 42

TOTAL_SAMPLES = 33120
DAY_SAMPLES = TOTAL_SAMPLES // 2
NIGHT_SAMPLES = TOTAL_SAMPLES - DAY_SAMPLES


def main():
    daytime = pd.read_csv(
        DAYTIME_MANIFEST
    )

    night = pd.read_csv(
        NIGHT_MANIFEST
    )

    if len(daytime) < DAY_SAMPLES:
        raise RuntimeError(
            "Not enough daytime samples."
        )

    if len(night) < NIGHT_SAMPLES:
        raise RuntimeError(
            "Not enough night samples."
        )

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
    print(
        f"Daytime samples: "
        f"{len(daytime_sample):,}"
    )

    print(
        f"Night samples:   "
        f"{len(night_sample):,}"
    )

    print(
        f"Total samples:   "
        f"{len(combined):,}"
    )

    print()
    print("Time-of-day distribution:")

    print(
        combined[
            "timeofday"
        ].value_counts()
    )

    print()
    print(
        f"Saved to:"
    )

    print(
        OUTPUT_MANIFEST
    )


if __name__ == "__main__":
    main()
