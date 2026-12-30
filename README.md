# Can Synthetic Low-Light Augmentation Improve Night-Time Object Detection?

**Deep Learning · Group 31 · Aarhus University · December 2026**

Mehdi Samanipour · Koorosh Moaveninejad · Awaz Khalil · Helan Osman

We tested whether a detector could learn to find objects at night by training on darkened daytime images. **Neither synthetic method improved the overall night-time score.** With the same number of images and epochs, an equal mix of real day and night images gave the best result. Mean average precision (mAP) rose from **15.99% to 19.73%**.

[Final measurements](results/final_test/final_test_summary.csv) · [Four configurations](configs/) · [Reproduction guide](docs/reproducibility/validation.md) · [Tests](tests/)

The sections below follow the eleven slides of the ten-minute presentation. Times mark the start of each slide, rounded to the nearest second. The repository contains the research code and results. The recording and submission documents are kept separately.

## 1. Research question · 00:00

Can we improve night-time detection using only daytime BDD100K images for the model updates? We compared two ways to simulate low light with a daytime baseline. A fourth run shows what happens when the detector learns from real night images.

## 2. Why night driving is harder · 00:57

Finding a pedestrian means predicting both **what** the object is and **where** it is. In daylight the person in blue is easy to see. At night, headlights can illuminate the road while a pedestrian stays in shadow. This change in what the model sees between training and use is a **distribution shift**.

<img src="results/figures/day_vs_night_examples.png" width="720" alt="Annotated BDD100K daytime scenes on the left and separate night scenes on the right">

The boxes show the original BDD100K annotations for cars, people, traffic signs and other objects. Each column contains different scenes. [View the labelling code](src/visualize_day_night.py).

## 3. BDD100K data · 01:57

BDD100K contains 100,000 driving clips. We use the annotated still frames and the original per-image JSON labels. We kept frames marked `daytime` or `night` and excluded dawn, dusk and undefined lighting. With seed 42, we set aside about 10% of each lighting group in the official training partition for development.

| Purpose | Day images | Night images | Source |
|---|---:|---:|---|
| Training pool | 33,120 | 25,226 | Official training split |
| Development | 3,680 | 2,802 | Official training split |
| Final evaluation | — | 3,929 | Official validation split |

The 25,226 night frames form the pool from which D samples. We reserved the 3,929 validation night frames for the final comparison after model selection. The filename `official_val_night_FINAL_TEST.csv` refers to this project holdout. The hidden BDD100K benchmark test set was never used.

The ten foreground classes are person, rider, car, truck, bus, train, motor, bike, traffic light and traffic sign. The [loader](src/dataset.py) maps them to [IDs 1–10](src/study.py), clips boxes to image boundaries and discards invalid boxes. The detector reserves label 0 for background.

[Split code](src/analyze_bdd100k.py) · [Image lists](outputs/metrics/) · [Annotation counts](docs/reproducibility/validation.md#image-lists-and-box-counts)

## 4. Four experiments with the same training budget · 03:07

| Run | Training policy | Day frames | Real night frames | Configuration |
|---|---|---:|---:|---|
| A | Original daytime images | 33,120 | 0 | [baseline.yaml](configs/baseline.yaml) |
| B | Simple darkening | 33,120 | 0 | [simple_lowlight.yaml](configs/simple_lowlight.yaml) |
| C | Composite synthetic low light | 33,120 | 0 | [realistic_lowlight.yaml](configs/realistic_lowlight.yaml) |
| D | Equal mix of real day and night | 16,560 | 16,560 | [real_day_night.yaml](configs/real_day_night.yaml) |

A, B and C share the same daytime image IDs. For D, we [sampled without replacement](src/create_real_day_night_manifest.py) from both training pools. The original code and saved checkpoints use `realistic_lowlight` for **C**. Only **D** uses real night images for BDD100K weight updates.

Each run completed **five epochs** with seed **42** and **33,120 images per epoch**. A batch of four gives 8,280 batches per epoch and 41,400 batches per run. Over five epochs, each run processed 165,600 image presentations including repeated frames.

The [training loop](src/train.py) uses stochastic gradient descent (SGD) with a fixed learning rate of 0.005, momentum of 0.9 and weight decay of 0.0005. We used two data-loading workers. Automatic mixed precision (AMP) uses 16-bit arithmetic for selected operations, with gradient scaling to reduce underflow. The number of batches is a training budget. AMP can skip an update when gradients are non-finite.

D contains 599,957 raw boxes compared with 658,455 for A–C. That is 58,498 fewer entries, or 8.88%, before the loader filters the boxes. Scene and class composition also vary.

## 5. Two ways to simulate low light · 04:00

In B and C, the [training transform](src/augmentations.py) makes a fresh random choice each time it loads an image. With probability **0.8** it changes the pixels. Otherwise it keeps the original image. The object labels and box coordinates stay fixed. Development and final images receive no random augmentation.

For normalised intensity $I$, brightness factor $b$ and exponent $\gamma$, the darkening step follows report equation (1), up to 8-bit rounding.

$$
I' \approx \operatorname{clip}\big((bI)^\gamma,0,1\big).
$$

For example, halving $0.8$ gives $0.4$. With $\gamma=2$, the new intensity is $(0.5 \times 0.8)^2=0.16$.

| Operation in order | B · Simple | C · Composite |
|---|---|---|
| Brightness factor | 0.25–0.65 | 0.20–0.60 |
| Gamma exponent | 1.3–2.2 | 1.4–2.4 |
| RGB scaling | — | 50% chance, R 0.85–1.10, G 0.85–1.05, B 0.90–1.20 |
| Gaussian noise | — | Always within C, standard deviation 0.005–0.035 on the 0–1 scale |
| Gaussian blur | — | 30% chance, radius 0.3–1.2 pixels |
| Local glare | — | 25% chance, strength 0.15–0.45 |

The ranges use uniform sampling. The percentages in the C column apply once the image has been selected for augmentation.

<img src="results/figures/lowlight_augmentation_examples.png" width="760" alt="Three BDD100K streets shown in daylight, after simple darkening and after composite synthetic effects">

Each row shows the same street. The [illustration script](src/visualize_augmentations.py) forces both policies on so we can compare their effects. The column labelled “Realistic Low-Light” shows C’s synthetic effects, including glare in the first row.

## 6. How Faster R-CNN finds the pedestrian · 04:58

We used transfer learning by fine-tuning a [Faster R-CNN pretrained on COCO](src/model.py). ResNet-50 extracts visual patterns. Its residual blocks add a learned change to a shortcut connection. The Feature Pyramid Network (FPN) combines information at several scales so the detector can handle a distant pedestrian and a nearby car.

1. **Find possible objects.** The Region Proposal Network (RPN) scores reference boxes called anchors and adjusts their locations and sizes.
2. **Identify and locate each object.** RoIAlign samples a fixed grid of features from each proposed region. The prediction head produces 11 class scores, including background, and refines the boxes. At inference, non-maximum suppression (NMS) removes lower-scoring duplicates within each class.

We replaced the COCO prediction head and kept the first convolution and first residual stage frozen. The model has 41,122,886 trainable parameters out of 41,345,286. A 1280 × 720 frame becomes 1024 × 576 before padding because the 1,024-pixel long-side limit takes precedence over the 640-pixel short-side target.

The training objective adds four losses from report equation (2). The RPN learns objectness and proposal offsets. The second stage learns class labels and box refinements. [Architecture and training checks](docs/reproducibility/validation.md#model-and-training-budget)

## 7. How we score a detection · 06:35

Intersection over Union (IoU) divides the area shared by two boxes by the area covered by either box. On slide 7 the boxes share 60 units and each has 20 units of its own.

$$
\mathrm{IoU}=\frac{60}{20+60+20}=0.60.
$$

With the correct class and one available ground-truth match, this detection passes at 0.50 and fails at 0.75. **Precision** is the fraction of detections that are correct. **Recall** is the fraction of labelled objects found. Average precision (AP) summarises the precision–recall curve as detections are ranked by confidence.

Our primary score, **mAP**, averages AP over ten foreground classes and ten IoU thresholds from 0.50 to 0.95 in steps of 0.05. [The evaluator](src/evaluate.py) uses TorchMetrics with the `faster_coco_eval` backend and accumulates results across the entire split. The confidence cutoff of **0.001** keeps low-scoring predictions for ranking. It is separate from the IoU thresholds used for matching.

## 8. Which epoch did we keep? · 07:22

Training loss decreased in all four runs. For A, it fell from 0.9091 to 0.8029, yet night development mAP peaked at **epoch 1**. We evaluated both development sets after each epoch and saved the first epoch with the highest night development mAP. For A–C, labelled night images informed this selection without updating the model weights.

<img src="results/figures/training_diagnostics.png" width="430" alt="Training loss falls for each model. Circles indicate the best night development scores at epochs 1, 5, 3 and 4 for A through D.">

The rings mark the [selected checkpoints](src/experiment_checks.py). [Training histories](results/training_history/) · [Development results by epoch](results/development/)

## 9. Final results on 3,929 real night images · 07:52

[Final evaluation](src/final_evaluate.py) uses the selected checkpoint from each run. The two development columns show performance at that checkpoint. The last four columns use only the held-out night images.

| Run | Epoch | Day dev mAP | Night dev mAP | Final night mAP | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 23.85% | 16.23% | 15.99% | 33.46% | 13.68% | 30.26% |
| B | 5 | 23.64% | 15.83% | 15.26% | 32.58% | 12.44% | 29.82% |
| C | 3 | 21.82% | 14.87% | 14.06% | 29.70% | 11.45% | 27.38% |
| D | 4 | 21.94% | 19.48% | **19.73%** | **41.29%** | **16.18%** | **33.45%** |

AP50 and AP75 measure AP at one IoU threshold each. AR@100 measures average recall with up to 100 detections per image.

<img src="results/figures/final_night_map.png" width="700" alt="Final night mAP is highest for D at 19.73%. Both synthetic runs score below A.">

**D gained 3.75 percentage points over A.** The relative gain was **23.45%**, rounded to about 23% in the presentation. We used the [unrounded scores](results/final_test/final_test_summary.csv) for both calculations.

$$
100(m_D-m_A)\approx 3.75\ \text{percentage points},\qquad
100\frac{m_D-m_A}{m_A}\approx 23.45\%.
$$

Here $m_A\approx0.15985583$ and $m_D\approx0.19734949$. Compared with A, the synthetic runs lost 0.73 points for B and 1.92 points for C. [Chart code](src/plot_experiment_comparison.py) · [Individual results](results/final_test/)

## 10. Daytime trade-off and pedestrian detection · 08:30

D improved night detection, but its daytime **development** mAP fell from A’s 23.85% to 21.94%. The [day minus night development gap](results/figures/domain_gap_selected.png) narrowed from 7.62 to 2.46 percentage points. Part of that change came from worse daytime performance.

C had the lowest overall night mAP, yet its final night AP for **person** rose from 17.13% in A to 18.23%. In the [per-class results](results/figures/final_ap_by_class.png), D exceeded A in nine classes. All four models scored zero AP for trains. [Scores by object size](results/figures/final_map_by_size.png)

## 11. Conclusion and next steps · 09:01

Within this experiment, learning from real night images worked best. Global darkening may hide useful details while missing the uneven lighting, shadows and reflections of real roads. We cannot identify which effect caused the drop because B and C also used different brightness and gamma ranges.

We tested one architecture and one random seed over five epochs per run. These are descriptive results. To see whether the pattern holds, we would vary one effect at a time and repeat the runs with different seeds.

## Verify the recorded results

Run the following command at the repository root with Python 3.11 or later. The audit uses only the standard library and the files in this checkout.

```bash
python src/audit_submission.py
```

The [audit](src/audit_submission.py) checks the split memberships, all 20 recorded epochs, loss components, checkpoint selection, class averages and the final summary. It writes `outputs/review/submission_audit.json`. It also recomputes both forms of the gain for D. Reproducing the predictions requires the dataset and model weights.

For installation, tests, fresh runs and checkpoint verification, see the [reproduction guide](docs/reproducibility/validation.md). The [archived version cited in the report](https://github.com/MehdiSamanipour/Deep_Learning/tree/678457441e9648a5b868ef3c202ec059dab511e7) preserves the earlier source files. The recorded histories and final measurements are unchanged here.

## References

- Yu et al., [BDD100K](https://arxiv.org/abs/1805.04687), CVPR 2020. [Dataset project](https://github.com/bdd100k/bdd100k)
- Ren et al., [Faster R-CNN](https://arxiv.org/abs/1506.01497), 2015.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR 2016.
- Lin et al., [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144), CVPR 2017.
- Lin et al., [Microsoft COCO](https://arxiv.org/abs/1405.0312), ECCV 2014.
- [Dive into Deep Learning](https://d2l.ai/), second edition, sections 2.6.3.1, 3.6, 13.4.2, 20.1, 20.2 and 20.8.3.
- M. Rafiei, *Convolutional Neural Networks 2*, Aarhus University, slides 33–45 and 53.
- [Torchvision Faster R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) and [TorchMetrics MeanAveragePrecision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html).
