# Reproducing the Group 31 comparison

The [README](../../README.md) follows the presentation. This guide maps those claims to the files in the submission. Run commands from the project root.

## Check the results without a GPU

```bash
python src/audit_submission.py
python -m unittest discover -s tests -v
```

The first command needs only Python 3.11 or later. It checks all six image lists, the 20 epoch records, the loss sums, the selected epochs, the class averages and the final scores. It recomputes the changes relative to A from the unrounded numbers and writes `outputs/review/submission_audit.json`.

The tests cover the recorded data and both numerical examples in the talk. Tests that need external Python packages are marked as skipped if their dependencies are absent. They use small artificial inputs for the loader and evaluator. They do not download weights or run training.

| What to inspect | File | Relationship to the report |
|---|---|---|
| Data membership | [Six manifests](../../outputs/metrics/) | Tables 1 and 2, slides 3 and 4 |
| Pixel transformations | [Augmentations](../../src/augmentations.py) | Equation (1), slide 5 |
| Detector and training | [Model](../../src/model.py), [trainer](../../src/train.py), [configurations](../../configs/) | Figure 2, equation (2) and table 3 |
| IoU and average precision | [Evaluator](../../src/evaluate.py) | Equations (3) and (4), slide 7 |
| Five epochs per run | [Histories](../../results/training_history/), [development results](../../results/development/) | Figure 3, slide 8 |
| Held-out night scores | [Summary CSV and per-class JSON](../../results/final_test/) | Table 4, slides 9 and 10 |
| Figures and timing | [Figures](../../results/figures/), [hardware benchmark](../../results/hardware_benchmark.json) | Figures 1 and 3–5, section 5 |

The original report cites [snapshot 6784574](https://github.com/MehdiSamanipour/Deep_Learning/tree/678457441e9648a5b868ef3c202ec059dab511e7). Its training histories, development and final scores, hardware benchmark and selected weight references are preserved. The current checkout consolidates duplicate files and drops machine-specific paths from the image lists. The metric files use fractions. The report and slides display percentages.

## Python environment

[requirements-lock.txt](../../requirements-lock.txt) records the original environment, including PyTorch 2.14.1+cu132 and Torchvision 0.29.1+cu132. Use a compatible Python and CUDA environment for training and final inference. The recorded versions require compatible NVIDIA wheels. The following commands assume a matching Python version and an activated virtual environment.

```bash
python -m pip install torch==2.14.1+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-lock.txt
python src/check_environment.py
```

For the data checks and numeric plots alone, use pandas, PyYAML, NumPy and Matplotlib. The detector tests also need PyTorch, Torchvision, Pillow, TorchMetrics and faster-coco-eval. Compatible CPU wheels suffice for those tests. The first actual detector construction may fetch the COCO weights.

## Image lists and box counts

The code expects [BDD100K](https://github.com/bdd100k/bdd100k) still images and the legacy JSON format with one file per image. Supply the data under the project root for training, inference or image examples.

```text
data/bdd100k/images/100k/train/<name>.jpg
data/bdd100k/images/100k/val/<name>.jpg
data/bdd100k/labels/100k/train/<name>.json
data/bdd100k/labels/100k/val/<name>.json
```

The [split script](../../src/analyze_bdd100k.py) sorts the annotations, then independently shuffles the day and night groups using seed 42. For each group it takes the integer part of 10% for development. The mixed training list draws 16,560 frames from each remaining pool without replacement and shuffles their combined order.

The archived lists already contain every ID needed to run the four configurations. To reconstruct D with those lists, use `python src/create_real_day_night_manifest.py`. To rebuild all six lists from the raw files, run both commands below.

```bash
python src/analyze_bdd100k.py
python src/create_real_day_night_manifest.py --rebuilt
```

New lists go to `outputs/review/metrics/`. The original image IDs, order and metadata remain under `outputs/metrics/`. Images are resolved by split and name. The audit checks for overlap by ID and by filename, but different frames can still show similar scenes.

| Training input | Images | Raw box entries | Mean boxes per frame |
|---|---:|---:|---:|
| A, B and C | 33,120 | 658,455 | 19.88 |
| D | 33,120 | 599,957 | 18.11 |

The `num_objects` field counts each `box2d` entry before filtering. The [dataset loader](../../src/dataset.py) keeps ten foreground classes, clips coordinates, rejects invalid boxes and carries crowd flags into evaluation. The exact number of retained targets requires the original annotations and image dimensions. The raw counts differ by 58,498 or 8.88% of the daytime total.

## Model and training budget

The pretrained detector freezes its initial convolution and first residual stage. The later residual stages, feature pyramid, proposal network and detection heads are trainable. The structure test constructs the network without retrieving weights. It checks the parameter counts, the 11-way predictor and the aspect-preserving resize.

| Module | Total parameters | Trainable |
|---|---:|---:|
| ResNet-50 body | 23,454,912 | 23,232,512 |
| Feature pyramid | 3,344,384 | 3,344,384 |
| Region proposal network | 593,935 | 593,935 |
| Region heads | 13,952,055 | 13,952,055 |
| Total | 41,345,286 | 41,122,886 |

The [benchmark](../../src/benchmark_training.py) uses three warm-up batches and times 20 batches of four images. The original RTX 4050 Laptop GPU measurement was 10.10 training images per second with 2.96 GiB of peak allocated memory. The archived key `peak_allocated_gb` represents bytes divided by $1024^3$. This is a timing estimate, separate from the accuracy comparison.

## Check the selected models

The portable ZIP contains the code, image lists, results, figures and [weight identifiers](checkpoint_manifest.json). The raw dataset and checkpoint binaries are separate. The four selected weights total approximately 1.32 GB. A Git LFS pointer is a reference to a binary.

If you received the ZIP, use a Git checkout for the optional model checks. The repository tracks only the four selected weight files on the current branch.

```bash
git clone https://github.com/MehdiSamanipour/Deep_Learning.git
cd Deep_Learning
```

If the checkout contains only pointers, the first command below fetches the four selected checkpoints. Verify the files before evaluation.

```bash
git lfs pull --include="outputs/experiments/*/best_night_map.pth"
python src/audit_submission.py --check-checkpoints
python src/audit_checkpoints.py
```

The first check verifies file sizes and SHA-256 hashes. The second checks checkpoint metadata, the selected epoch, finite tensors and strict model loading. It also checks the historical pointers if the original commit is present locally.

With the raw data, selected weights and a CUDA GPU, run the held-out comparison in a new directory.

```bash
python src/final_evaluate.py --output-dir outputs/reevaluation/run_01
```

Each selected model sees the same 3,929 night images. The evaluation script refuses to overwrite a previous comparison. The recorded final results are in `results/final_test/`.

## Train a fresh set of four models

Use the same empty run directory for all four configurations. Training and final evaluation require CUDA. These commands create new local results and leave the published measurements in place.

```bash
python src/train.py --config configs/baseline.yaml --run-root outputs/reproduction/run_01
python src/train.py --config configs/simple_lowlight.yaml --run-root outputs/reproduction/run_01
python src/train.py --config configs/realistic_lowlight.yaml --run-root outputs/reproduction/run_01
python src/train.py --config configs/real_day_night.yaml --run-root outputs/reproduction/run_01
python src/final_evaluate.py --run-root outputs/reproduction/run_01 --output-dir outputs/reevaluation/fresh_01
```

Every run keeps the first highest night development mAP across the five epochs. For example, A reached 16.23% at epoch one and 15.66% at epoch five. The final-night mAP of 15.99% belongs to the selected epoch. The metric at epoch five is a development score.

For a short diagnostic, add `--smoke-test` to a training command. It stops after at most 100 batches and saves under `outputs/review/smoke/`. To resume an interrupted full run, use the same arguments and pass `--resume` with that run’s `last.pth`. The history, last checkpoint and best checkpoint must agree. Random generator states are not stored, so a resumed run can differ from an uninterrupted run.

## Rebuild figures

```bash
python src/plot_experiment_comparison.py
```

This command reads the recorded metrics and saves the five quantitative charts under `outputs/review/figures/final_analysis/`. Run `python src/visualize_day_night.py` and `python src/visualize_augmentations.py` with the raw frames to inspect the labelled scenes and the two transforms. The illustration uses a fixed seed for both Python and PyTorch and forces the selected transformations on. The image examples are illustrations of the input data. They do not measure prediction quality.
