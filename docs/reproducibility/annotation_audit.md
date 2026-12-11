# Annotation counts and the experimental budget

## What we counted

We summed `num_objects` in the two saved training manifests. The result agrees with the PowerShell totals obtained in the local project.

| Training set | Images | Manifest-level bounding-box annotations | Mean per image |
|---|---:|---:|---:|
| Daytime, used by A, B and C | 33,120 | 658,455 | 19.88 |
| Real day/night, used by D | 33,120 | 599,957 | 18.11 |

A, B and C use the same daytime image identifiers and annotation entries. The transforms for B and C change image appearance, without changing box coordinates or class labels. D contains 16,560 daytime images and 16,560 night images, sampled from the two training pools.

The difference in the annotation totals is

\[
658{,}455-599{,}957=58{,}498.
\]

Relative to the daytime manifest, the mixed manifest has

\[
\frac{58{,}498}{658{,}455}\times100\%\approx8.88\%
\]

fewer bounding-box annotation entries. The mean counts are calculated by dividing each total by 33,120 images. These are counts for one pass through a manifest; seeing the same annotations in later epochs does not create additional independent annotations.

## What `num_objects` means

In [analyze_bdd100k.py](../../src/analyze_bdd100k.py), `extract_objects()` includes an object whenever it has a `box2d` entry. The count is made before the dataset loader constructs the training target.

In [dataset.py](../../src/dataset.py), `_build_target()` filters categories against its class mapping, clips coordinates to the image boundaries, and discards a box if its resulting width or height is not positive. For this reason, the table reports **manifest-level bounding-box annotations before loader filtering**. It does not claim that all 658,455 or 599,957 entries became valid training targets.

The raw per-image annotation JSON files and image dimensions are not included in the submission code ZIP. We therefore cannot establish the exact retained target count from the CSVs alone. This is a limit of the available evidence, rather than a reason to silently treat the raw and retained counts as equal.

## What this changes in the interpretation

All four experiments use 33,120 images per epoch, batch size 4 and a maximum of five epochs. This gives the same nominal maximum image and batch budget. It does not give the same number of annotation entries, the same class frequencies or the same scene composition.

Experiment D achieves the highest recorded final-night mAP while using fewer raw annotation entries. Its improvement is therefore not accompanied by an increase in the manifest-level annotation count. However, the comparison does not isolate night-time appearance from the other distribution changes introduced by replacing half of the daytime images. We describe D as a real-night supervision reference under a matched image and epoch budget, not as a fully annotation-matched causal experiment or a guaranteed upper bound.

## Reproduce the count check

From the project directory in Windows PowerShell:

```powershell
Import-Csv outputs/metrics/daytime_train.csv |
    Measure-Object -Property num_objects -Sum

Import-Csv outputs/metrics/real_day_night_train.csv |
    Measure-Object -Property num_objects -Sum
```

The complete portable audit uses only Python's standard library:

```powershell
python src/audit_submission.py
```

Its [JSON output](submission_audit.json) contains the totals, file hashes, time-of-day counts, duplicate-identifier checks, train/development/final identifier-overlap checks and consistency checks for the selected epochs and saved final metrics. It also checks that the mixed images belong to their corresponding recorded training pools.

The checks use `(split, name)` to identify an image. Zero identifier overlap supports separation at the manifest level; it does not prove that different images contain independent scenes. The audit never loads a detector, performs inference or retrains a model. Agreement between saved JSON and CSV results is an internal consistency check, not an independent reproduction of predictions.

## Checkpoint availability

The four selected checkpoint binaries are omitted from `Group31_Code.zip`. Their identities are recorded in [checkpoint_manifest.json](checkpoint_manifest.json), as read from the Git LFS pointers at repository snapshot `678457441e9648a5b868ef3c202ec059dab511e7`. The pointer is a small text reference; it is not the checkpoint itself.

After obtaining the real checkpoint files in a Git checkout, the optional command below verifies their sizes and SHA-256 hashes. The standard audit does not require or inspect their contents.

```powershell
python src/audit_submission.py --check-checkpoints
```

These checkpoint payloads were not downloaded, loaded or evaluated during this submission-file audit.
