# Can Synthetic Low-Light Augmentation Improve Night-Time Object Detection?

**A study with matched image and epoch budgets on BDD100K — Deep Learning, Aarhus University, Group 31**

Mehdi Samanipour · Koorosh Moaveninejad · Awaz Khalil · Helan Osman

## Final deliverables

The revised [report PDF](report/Group31_Deep_Learning.pdf), [complete LaTeX source](report/main.tex), [English individual-video script](video/Individual_Discussion_Video.md) and [video reading copy](video/Individual_Discussion_Video.pdf) are included in this repository. The report retains three body pages plus references; the spoken video text contains 1,297 written words, approximately ten minutes with natural pauses. The [source audit](docs/reproducibility/course_source_audit.md) identifies the supplied lecture and textbook sections used in the report.

To rebuild the delivery archives from this full checkout after compiling the report and video reading copy:

```powershell
python scripts/export_submission.py --output-dir ../Group31_Delivery
```

The [Windows synchronization script](scripts/Sync_Local_Project.ps1) updates an existing `main` checkout by fast-forward and preserves local changes in a stash for review. It does not automatically reapply the previous changes. See [final review notes](docs/reproducibility/final_review.md) for what was actually checked.

Department of Electrical and Computer Engineering, Aarhus University, Denmark  
December 2026

## 1. Research question

To what extent can synthetic low-light augmentation reduce the day-to-night domain shift of a pretrained object detector?

A detector trained on daytime images may generalize poorly to night-time driving scenes because the appearance of objects and backgrounds changes with illumination, contrast, sensor noise and artificial lighting. Our study tests whether photometric transformations of daytime images can provide useful night-time training information without acquiring additional labelled night images.

The contribution is a **comparison with matched image and maximum-epoch budgets** of two synthetic low-light strategies, a daytime-only baseline, and a real day/night reference. We hold the detector architecture, initialization procedure, training-set size, maximum number of epochs and evaluation protocol fixed. Matching the number of images does not match the number of annotations or the scene and class distributions. We do not propose a new detector architecture.

**Main finding:** Neither synthetic augmentation strategy improved aggregate final-night mAP over the daytime baseline under the tested settings. Including real night images improved final-night mAP from **15.99% to 19.73%**. The result is informative even though the original augmentation hypothesis was not supported.

## 2. Dataset and experimental protocol

The project uses the [BDD100K dataset](https://bdd-data.berkeley.edu/) and its original image annotations, including bounding boxes and the time-of-day attribute. The official training and validation partitions contain 70,000 and 10,000 images, respectively. We do not use the unlabelled official test partition; our final night test is a held-out subset of the official validation partition.

![Annotated daytime and night-time examples](outputs/figures/day_vs_night_examples.png)

*Figure 1. Examples from the real daytime and night-time training pools, with BDD100K annotations.*

The ten foreground classes are **person, rider, car, truck, bus, train, motor, bike, traffic light and traffic sign**. Background is class 0, giving 11 output classes in the detector.

The manifests are generated with seed 42. A 10% development subset is taken from each of the official training daytime and night-time pools. Dawn/dusk and undefined time-of-day images are excluded from the four main experiments.

| Split | Images | Purpose |
|---|---:|---|
| Daytime training | 33,120 | A, B and C; source pool for D |
| Daytime development | 3,680 | Monitor daytime performance |
| Night-time training | 25,226 | Source pool for D |
| Night-time development | 2,802 | Checkpoint selection |
| Official validation, night | 3,929 | Final evaluation only |

The training and development subsets come from the official training partition. Final-night images are not used in training or checkpoint selection. The same final-night images are used for all four selected models.

### Controlled experiments

| ID | Configuration | Training information | Images per epoch |
|---|---|---|---:|
| A | [baseline.yaml](configs/baseline.yaml) | Real daytime only | 33,120 |
| B | [simple_lowlight.yaml](configs/simple_lowlight.yaml) | Same daytime images, simple synthetic low light | 33,120 |
| C | [realistic_lowlight.yaml](configs/realistic_lowlight.yaml) | Same daytime images, composite synthetic low light | 33,120 |
| D | [real_day_night.yaml](configs/real_day_night.yaml) | 16,560 real daytime + 16,560 real night | 33,120 |

Experiment D is a real-night supervision reference, not a theoretically guaranteed upper bound. Its balanced subset is sampled without replacement from the two training pools by [create_real_day_night_manifest.py](src/create_real_day_night_manifest.py).

### Annotation-count limitation

Summing the `num_objects` column in the two training manifests gives the following counts. A, B and C use the same daytime manifest; the synthetic transforms change appearance while retaining its annotations.

| Training manifest | Images | Manifest-level bounding-box annotations | Mean annotations per image |
|---|---:|---:|---:|
| Daytime, used by A–C | 33,120 | 658,455 | 19.88 |
| Real day/night, used by D | 33,120 | 599,957 | 18.11 |

D contains **58,498 fewer manifest-level annotations**, or **8.88% fewer** relative to the daytime manifest. These counts describe the available annotation entries for one pass through each manifest; they are not new independent annotations in each epoch.

The distinction between manifest entries and training targets matters here. In [analyze_bdd100k.py](src/analyze_bdd100k.py), `num_objects` counts objects with a `box2d` entry. The [dataset loader](src/dataset.py) then filters categories, clips coordinates to the image boundaries and discards boxes with non-positive width or height. The totals above are therefore **counts before those loader filters**, rather than a verified count of the final valid targets. The original annotation JSON files and image dimensions would be needed to establish the latter.

The higher final-night score for D is observed despite its smaller raw annotation count. However, the comparison does not isolate a causal effect of night-time appearance: object density, class frequencies and scene composition also change when half of the daytime images are replaced. Our controlled budget is the number of images and maximum epochs, not the number of labelled objects. The count calculation and its limits are documented in the [annotation audit](docs/reproducibility/annotation_audit.md).

## 3. Network and transfer learning

The detector is Torchvision Faster R-CNN with a ResNet-50 Feature Pyramid Network (FPN), initialized from COCO-pretrained weights. Transfer learning reuses learned visual features instead of learning the complete detection pipeline from random initialization.

The main stages are:

```text
RGB image
    |
ResNet-50 + FPN -- multi-scale feature maps
    |
Region Proposal Network (RPN) -- candidate object regions
    |
RoI feature extraction from the feature maps and proposals
    |
Classification + bounding-box regression
    |
Class labels, confidence scores and bounding boxes
```

ResNet residual connections support optimization of deep feature extractors, while FPN combines features at different spatial scales. This is relevant to driving scenes, where the apparent size of an object depends strongly on its distance from the camera.

Faster R-CNN separates proposal generation from final classification and localization. It is suitable for the controlled study because the detector can remain fixed while the training distribution changes. We did not benchmark other detector architectures, so this is not a claim that Faster R-CNN is universally better than one-stage detectors.

In [model.py](src/model.py), the COCO box predictor is replaced with a new 11-class FastRCNNPredictor. The code does not explicitly set `trainable_backbone_layers`, so it inherits the pretrained model's Torchvision default.

A local architecture audit on 10 December 2026 reconstructed the unchanged model using Python 3.14.7, PyTorch 2.14.1+cu132 and Torchvision 0.29.1+cu132. It confirmed the following parameter counts:

| Module | Total parameters | Trainable | Frozen |
|---|---:|---:|---:|
| ResNet-50 body | 23,454,912 | 23,232,512 | 222,400 |
| FPN | 3,344,384 | 3,344,384 | 0 |
| RPN | 593,935 | 593,935 | 0 |
| RoI heads (including box predictor) | 13,952,055 | 13,952,055 | 0 |
| **Complete detector** | **41,345,286** | **41,122,886** | **222,400** |

The initial convolution (9,408 parameters) and residual stage `layer1` (212,992 parameters) are frozen; residual stages `layer2`, `layer3` and `layer4`, FPN, RPN and the RoI heads are trainable. The new box predictor has 56,375 parameters, already included in the RoI-head count. The trainable fraction is 99.46% by parameter count. Non-parameter buffers are not counted.

This is partial backbone fine-tuning, not full-layer unfreezing or head-only feature extraction. It retains the early pretrained parameters while allowing the later representation and detection heads to adapt. The audit reconstructed the architecture without training or loading the saved BDD100K checkpoints; it verifies the model builder in the restored environment rather than independently establishing the provenance of each historical checkpoint.

The shorter image side targets 640 pixels, subject to a maximum longer side of 1024 pixels. For a 1280 × 720 input, the resulting pre-padding dimensions are approximately 1024 × 576. The aspect ratio is preserved.

### Detection objective

The training loop sums the four losses returned by the detector:

$$
\mathcal{L}=
\mathcal{L}_{\mathrm{RPN,cls}}+
\mathcal{L}_{\mathrm{RPN,box}}+
\mathcal{L}_{\mathrm{RoI,cls}}+
\mathcal{L}_{\mathrm{RoI,box}}.
$$

The RPN losses train foreground/background objectness and proposal localization. The RoI losses train final class prediction and bounding-box refinement. Both classification and localization are necessary because object detection must identify what is present and where it is located.

See [model.py](src/model.py), [dataset.py](src/dataset.py) and [train.py](src/train.py).

## 4. Synthetic low-light augmentation

The transforms operate on image appearance, not geometry. Consequently, the original bounding-box coordinates and class labels remain unchanged. This assumes the transformed objects remain sufficiently visible for the annotations to be useful.

For both synthetic strategies, a transformation is applied on the fly with probability 0.8; otherwise the original daytime image is used. This is a per-access probability, not a fixed subset of 80% of the training images.

For a normalized intensity $I\in[0,1]$, the idealized brightness and gamma transformation is

$$
I'=\operatorname{clip}\left((bI)^\gamma,0,1\right).
$$

Here $b$ reduces global brightness and $\gamma>1$ further suppresses lower intensities. PIL image operations introduce finite-precision quantization, so this expression describes the idealized transformation rather than exact integer pixel arithmetic.

| Parameter | B: Simple | C: Composite |
|---|---|---|
| Application probability | 0.8 | 0.8 |
| Brightness factor $b$ | 0.25–0.65 | 0.20–0.60 |
| Gamma $\gamma$ | 1.3–2.2 | 1.4–2.4 |
| RGB channel scaling | — | Probability 0.50 |
| Additive Gaussian noise $\sigma$ | — | 0.005–0.035 |
| Gaussian blur | — | Probability 0.30; radius 0.3–1.2 |
| Local glare | — | Probability 0.25 |

In C, noise is added whenever augmentation is applied. The remaining probabilities are conditional on applying the composite transform. The RGB scaling ranges are R: 0.85–1.10, G: 0.85–1.05, B: 0.90–1.20. The additive noise is generated on normalized image tensors and clipped to [0,1].

$$
I_{\mathrm{noise}}=\operatorname{clip}(I'+\epsilon,0,1),
\qquad \epsilon\sim\mathcal{N}(0,\sigma^2).
$$

For local glare, a spatial Gaussian mask blends the image with a warm light colour. The transformations are applied in this order: brightness, gamma, optional channel scaling, noise, optional blur, optional glare.

![Original and augmented daytime examples](outputs/figures/lowlight_augmentation_examples.png)

*Figure 2. Original, simple and composite low-light examples. The illustrated transforms are forced on for comparison; actual training uses the 0.8 application probability.*

The composite transform is a heuristic approximation, not a calibrated physical camera model. Its brightness and gamma ranges also differ from B; consequently the B–C comparison cannot isolate the effect of any single additional component. Implementation: [augmentations.py](src/augmentations.py).

## 5. Training and evaluation

All four models use the same nominal maximum training budget.

| Setting | Value |
|---|---|
| Optimizer | SGD |
| Learning rate | 0.005 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Batch size | 4 |
| Epochs | 5 |
| Automatic mixed precision (AMP) | Enabled |
| DataLoader workers | 2 |
| Seed | 42 |
| Detection score threshold for evaluation | 0.001 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM |

The hardware benchmark measured approximately 10.10 training images/s and 2.96 GiB peak allocated GPU memory with batch size 4. This supported a feasible local training budget. Each run processes 8,280 batches per epoch and 41,400 batches over five epochs. AMP is used to reduce computational and memory costs; the number of successful optimizer updates need not be identical to the nominal number of batches.

SGD with momentum is a practical fine-tuning choice, and weight decay regularizes the trainable parameters. These are fixed experimental settings, not the result of an exhaustive hyperparameter search. Five epochs define an equal nominal training-step and image budget, rather than equal wall-clock time or guaranteed convergence for every variant.

After each epoch, the unaugmented daytime and night-time development sets are evaluated. The saved best_night_map.pth checkpoint maximizes night-development mAP. Final evaluation uses only the selected checkpoints, not the last epoch by default.

![Baseline loss curve](outputs/figures/baseline_training_loss.png)

![Baseline development mAP](outputs/figures/baseline_dev_map.png)

*Figure 3. Baseline optimization and development performance. Training loss continues to fall after the best night-development epoch, illustrating why checkpoint selection uses development performance rather than training loss alone.*

### Evaluation metrics

Intersection over Union (IoU) measures overlap between predicted and ground-truth bounding boxes:

$$
\operatorname{IoU}(B_p,B_g)=
\frac{|B_p\cap B_g|}{|B_p\cup B_g|}.
$$

Average Precision (AP) summarizes the precision–recall curve for one class at a specified IoU threshold. The primary metric is COCO-style mAP averaged across evaluated foreground classes and the ten IoU thresholds 0.50, 0.55, ..., 0.95:

$$
\mathrm{mAP}_{50:95}=
\frac{1}{10}\sum_{k=0}^{9}
\mathrm{mAP}_{0.50+0.05k}.
$$

AP50 and AP75 report the class-averaged AP at the respective IoU thresholds. AR@100 measures average recall with at most 100 detections per image. Size-specific AP and per-class AP are also stored. Evaluation uses TorchMetrics MeanAveragePrecision with the faster_coco_eval backend. The score threshold is held at 0.001 across all runs to retain low-confidence detections for ranking.

See [evaluate.py](src/evaluate.py) and [final_evaluate.py](src/final_evaluate.py).

## 6. Measured results

The following values come from the stored experiment histories and final-test JSON/CSV files, not from a new training run.

| ID | Selected epoch | Day dev mAP | Night dev mAP | Final night mAP | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 23.85% | 16.23% | 15.99% | 33.46% | 13.68% | 30.26% |
| B | 5 | 23.64% | 15.83% | 15.26% | 32.58% | 12.44% | 29.82% |
| C | 3 | 21.82% | 14.87% | 14.06% | 29.70% | 11.45% | 27.38% |
| D | 4 | 21.94% | 19.48% | **19.73%** | **41.29%** | **16.18%** | **33.45%** |

Relative to A, the final-night mAP differences for B, C and D are -0.73, -1.92 and +3.75 percentage points, respectively (computed before rounding).

The development-domain gap is defined at each selected checkpoint as

$$
\Delta_{\mathrm{dev}}=
\mathrm{mAP}_{\mathrm{day,dev}}-
\mathrm{mAP}_{\mathrm{night,dev}}.
$$

| ID | Development-domain gap |
|---|---:|
| A | 7.62 percentage points |
| B | 7.81 percentage points |
| C | 6.94 percentage points |
| D | 2.46 percentage points |

C illustrates that a smaller domain gap is not necessarily a better detector: its daytime and night-time performance are both lower than A. D improves night performance and reduces the gap, at the cost of somewhat lower daytime development mAP than A.

### AP by object size (final night test)

| ID | Small | Medium | Large |
|---|---:|---:|---:|
| A | 5.46% | 16.66% | 31.89% |
| B | 5.47% | 16.31% | 28.53% |
| C | 5.26% | 14.37% | 26.48% |
| D | 8.14% | 21.19% | 36.28% |

Small objects are difficult for all four models. Reduced resolution and low contrast are plausible contributing factors, but their effects were not separately measured. The aggregate decrease for C also does not hold for every class: person AP increases from 17.13% (A) to 18.23% (C).

**Result files:** [Final test summary](outputs/final_test/final_test_summary.csv), [per-experiment JSON](outputs/final_test/), [training histories](results/training_history/), [development evaluation](results/development/), and [hardware benchmark](outputs/metrics/hardware_benchmark.json).

## 7. Interpretation and limitations

The results do not support the original expectation that the tested low-light transformations would improve aggregate night-time detection. A plausible explanation is that globally darkened daytime images do not reproduce the spatial illumination, headlight effects and appearance of real night scenes, and strong darkening may suppress useful object features. These mechanisms remain hypotheses rather than experimentally isolated causes.

Real night training performs best within the tested budget, suggesting that genuine target-domain examples provide information the synthetic transforms did not sufficiently reproduce.

Important limitations:

- Each configuration has one recorded training run with seed 42. No multi-seed confidence intervals or statistical significance tests are available.
- The brightness/gamma distributions and additional effects differ between B and C. An ablation with matched illumination severity is needed to isolate noise, blur, colour or glare.
- Augmentation intensity and application probability are not optimized independently; five epochs may be insufficient for some variants.
- A–C contain the same daytime images, but D replaces half of them with night-time images. The manifests contain 658,455 bounding-box annotation entries for A–C and 599,957 for D, before loader filtering. Matching image counts does not match annotation counts, class frequencies or scene distributions.
- BDD100K class imbalance, small objects and annotation quality can influence class-wise performance.
- COCO pretraining is common to all variants; the baseline is daytime-only during BDD100K fine-tuning, not necessarily throughout all pretraining.
- Final evaluation is on BDD100K night scenes, not an independent driving dataset or a real-time safety validation.

Future work should first compare luminance distributions on training data, test milder augmentation strengths, match severity across B/C, isolate individual effects and repeat runs with multiple seeds. A longer training budget and a higher input resolution could also be tested separately.

## 8. Reproducibility

### Repository layout

```text
configs/                   Four YAML experiment configurations
src/                       Dataset, augmentations, model, training and evaluation
outputs/metrics/           Split manifests and benchmark
outputs/experiments/       Histories, epoch evaluations and LFS checkpoints
outputs/final_test/        Final-night evaluation results
outputs/figures/           Original generated figures
results/                   Convenient copies of recorded results and figures
requirements-lock.txt      Recorded Python dependency versions
docs/reproducibility/      Annotation audit, recorded-file checks and checkpoint identities
```

Raw dataset images, raw annotation files, local virtual environments, third-party checkout directories and temporary archives are excluded from Git. Model checkpoints are tracked using Git LFS.

### What the submission ZIP contains

`Group31_Code.zip` is a portable copy of the project code, configuration files, split manifests, recorded histories, evaluation results, available figures and reproducibility notes. The final submission bundle also provides the report PDF, its complete LaTeX source and figures, and the individual-video speaking script. The actual recorded video must be created and submitted separately by the student.

The code ZIP excludes the raw BDD100K JPEG images, original per-image annotation JSON files, model checkpoint binaries, the Python virtual environment, `.git` history and third-party course material. It also excludes Git LFS pointer files so that a small text pointer cannot be mistaken for a usable checkpoint. The [checkpoint manifest](docs/reproducibility/checkpoint_manifest.json) records the exact SHA-256 identities and expected sizes of the four selected checkpoints, totalling 1,321,718,992 bytes (about 1.32 GB).

| Task | Possible from the code ZIP alone? | Additional requirements |
|---|---|---|
| Inspect code, configs, counts and stored results | Yes | A text editor; Python for the audit below |
| Check manifest totals, image-identifier separation and saved metric consistency | Yes | Python standard library only |
| Regenerate plots from stored histories and final metrics | Yes | Plotting dependencies such as NumPy, pandas and Matplotlib |
| Compile the report | From the report source and supplied figures | A LaTeX installation or Overleaf |
| Regenerate annotated daytime/night-time or augmentation image examples | No | The original BDD100K images and JSON labels |
| Repeat final model evaluation | No | Raw dataset files, four real checkpoint binaries and the compatible evaluation environment |
| Retrain the experiments | No | Raw dataset files, COCO initialization weights and the compatible training environment |

The included result files let a reader inspect and recalculate the reported comparisons. They do not independently reproduce the model predictions. Repeating training or evaluation requires the omitted assets and may also depend on software versions, hardware and stochastic execution.

To audit the files included in the ZIP without PyTorch, CUDA or the raw dataset:

```powershell
python src/audit_submission.py
```

The script writes [submission_audit.json](docs/reproducibility/submission_audit.json), checks the reported annotation totals and selected epochs, and compares the saved final metrics with the summary CSV. A passed audit means that these recorded files agree; it does not mean that training or inference was rerun. It also checks overlap by `(split, name)` identifier, which does not establish independence of scene content.

### Environment setup (Windows PowerShell)

The original environment recorded Python 3.14.7, PyTorch 2.14.1+cu132 and Torchvision 0.29.1+cu132. The original hardware benchmark identifies an NVIDIA GeForce RTX 4050 Laptop GPU. During the local environment recovery and architecture audit on 10 December 2026, the same software versions imported successfully and CUDA was reported available on an NVIDIA T1000 8GB. The current GPU is therefore distinct from the original benchmark hardware; the historical training times and memory results are not measurements of the T1000.

Use a Python version and CUDA-enabled wheels compatible with the lock and your NVIDIA driver. The lock is a record of the original environment, not a guarantee of installation on every platform.

For a lightweight checkout of code and results without automatically downloading all LFS checkpoints:

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/MehdiSamanipour/Deep_Learning.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd Deep_Learning

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.14.1+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-lock.txt
python src/check_environment.py
```

Use the official PyTorch installation instructions for a compatible alternative environment if the exact original wheels are unavailable. Record any package-version changes. Training and final evaluation require CUDA in the current scripts. The first model construction may also require downloading COCO weights.

To inspect which parameters are trainable in the installed environment without training a model:

```powershell
python -c "import sys; sys.path.insert(0,'src'); from model import build_model; m=build_model(); print('Trainable:', sum(p.numel() for p in m.parameters() if p.requires_grad)); print('Total:', sum(p.numel() for p in m.parameters())); print('\n'.join(n for n,p in m.backbone.body.named_parameters() if p.requires_grad))"
```

### Download and prepare BDD100K

Obtain the official 100K images and original per-image labels from the BDD100K project, subject to its dataset terms. Extract the paired JPEG/JSON files into the following structure:

```text
data/bdd100k/
    images/100k/train/*.jpg
    images/100k/val/*.jpg
    labels/100k/train/*.json
    labels/100k/val/*.json
```

The code expects per-image JSON annotations containing frames, objects, box2d and attributes, including timeofday. Other annotation releases may need conversion and are not interchangeable without checking the schema.

Regenerate the manifests locally in a separate reproduction checkout:

```powershell
python src/analyze_bdd100k.py
python src/create_real_day_night_manifest.py
```

This is particularly important for the visualization scripts, since the stored manifest image_path and json_path columns can contain machine-specific paths. The training dataset resolves images and labels from the configured data root, split and image name.

### Diagnostics

Run these checks before full training in a separate reproduction checkout:

```powershell
python src/test_dataset.py
python src/test_model.py
python src/test_training_step.py
python src/test_evaluation.py
python src/benchmark_training.py
```

The evaluation sanity-check output is from a newly initialized BDD100K prediction head and is not an experimental result.

### Train the four configurations

The repository already contains completed run histories. The trainer deliberately refuses to overwrite an existing history when starting a new full run. To reproduce the experiments, work in a separate clone and archive the existing outputs/experiments and outputs/final_test directories before starting, keeping their original contents intact elsewhere. Do not remove the recorded results from the main project.

In that separate checkout:

```powershell
python src/train.py --config configs/baseline.yaml
python src/train.py --config configs/simple_lowlight.yaml
python src/train.py --config configs/realistic_lowlight.yaml
python src/train.py --config configs/real_day_night.yaml
```

An optional --smoke-test flag checks the first 100 batches without full development evaluation; it writes to a separate smoke-test experiment directory. The --resume option can resume from last.pth, but exact equivalence to an uninterrupted stochastic run is not guaranteed.

### Evaluate the existing selected checkpoints

If you want to reproduce evaluation without training again, download only the four selected checkpoints using LFS **inside a real Git checkout**. An extracted code ZIP does not contain `.git`, so `git lfs pull` cannot run in that folder on its own. Use the clone instructions above, or use your existing project checkout with the same repository remote.

```powershell
git lfs pull --include="outputs/experiments/*/best_night_map.pth"
git lfs ls-files
python src/audit_submission.py --check-checkpoints
```

The optional checkpoint audit verifies each binary's expected size and SHA-256 against the saved checkpoint manifest; it rejects missing files and LFS pointers. These identities were read from the repository's LFS metadata. The checkpoint payloads were not downloaded or evaluated during the submission-file audit. LFS download availability and quotas depend on repository access and hosting conditions.

After the dataset and final-test manifest are available:

```powershell
python src/final_evaluate.py
```

This script loads the four selected checkpoints from their original paths and writes results to outputs/final_test. Preserve the published results before rerunning it. Do not use the final test to choose new augmentation parameters or checkpoints.

### Generate the original figures

The plots based only on recorded numeric results can be regenerated without the raw images or checkpoints:

```powershell
python src/plot_baseline_results.py
python src/plot_experiment_comparison.py
python src/plot_course_metrics.py
```

The course-metric figures use `mAP@0.50` (the recorded AP50 values). Their marked checkpoints remain the original epochs selected using night-development `mAP@0.50:0.95`; the AP50 plots do not define a different selection rule.

The following two image-example scripts additionally require the raw dataset and valid manifest paths:

```powershell
python src/visualize_day_night.py
python src/visualize_augmentations.py
```

The augmentation illustration script fixes Python's random seed but does not explicitly fix the PyTorch noise RNG; a newly generated noise realization may therefore differ from the committed illustration.

## 9. References

- Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020. [Paper](https://arxiv.org/abs/1805.04687) · [Dataset project](https://github.com/bdd100k/bdd100k)
- Ren et al., *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*, 2015. [Paper](https://arxiv.org/abs/1506.01497)
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [Paper](https://arxiv.org/abs/1512.03385)
- Lin et al., *Feature Pyramid Networks for Object Detection*, CVPR 2017. [Paper](https://arxiv.org/abs/1612.03144)
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014. [Paper](https://arxiv.org/abs/1405.0312)
- Zhang et al., *Dive into Deep Learning*, computer vision chapter (region-based CNNs and fine-tuning). [Book](https://d2l.ai/)
- Aarhus University, Deep Learning course materials on object detection, optimization, generalization and transfer learning (course-provided slides).
- [Torchvision Faster R-CNN documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) and [TorchMetrics MeanAveragePrecision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html).

## 10. Documentation and result provenance

This README documents the recorded project experiments associated with commit [393b20b](https://github.com/MehdiSamanipour/Deep_Learning/commit/393b20b875d5360dfe64eab44edf875cca0f9a18). The final submission review started from repository snapshot [6784574](https://github.com/MehdiSamanipour/Deep_Learning/commit/678457441e9648a5b868ef3c202ec059dab511e7). The documentation and recorded-file audit do not retrain the models, run inference or modify the original experimental outputs. Raw datasets and third-party material remain subject to their own terms. The repository is an academic research project, not a production or safety-certified driving system.

## 11. Prespecified follow-up study (not yet measured)

The six remaining experimental limitations are addressed by a separate [follow-up protocol](docs/reproducibility/extended_study.md), [training/evaluation runner](src/extended_study.py), [target/error diagnostics](src/extension_diagnostics.py), and [complete extended LaTeX source](report/main_extended.tex). The original PDF and recorded results remain unchanged. The extension requires the raw dataset and CUDA; no new model results are claimed. Follow the protocol to obtain genuine measurements before using any supplemental results. New runs are isolated under outputs/extended_study/ and are excluded from Git.
