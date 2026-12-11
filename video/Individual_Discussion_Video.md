# Individual Discussion Video

**Speaker:** Mehdi Samanipour
**Project:** Can Synthetic Low-Light Augmentation Improve Night-Time Object Detection?
**Group:** 31

## Recording notes — do not read aloud

Read only the paragraphs under **Spoken script**. The time ranges and visual cues are rehearsal guides, not part of the speech. Use the existing report, figures and result table on screen. Pause briefly when changing figures and when giving the main numerical comparison. The script describes the group experiment and your interpretation without assigning unverified responsibilities to individual group members.

The requested target is approximately ten minutes. Speaking time depends on how quickly you explain the figures and pronounce the numbers; rehearse once with a timer before recording the final version. A separate timing count is provided at the end.

## 1. Question and motivation | approximately 0:00–0:55

**Visual cue:** Show the title and `day_vs_night_examples.png`.

### Spoken script

Hello, my name is Mehdi Samanipour, and I am presenting my individual discussion of our Group 31 project on night-time object detection.

Our question was whether synthetic low-light augmentation could improve detection at night without adding real night images to the training set.

Object detection means predicting both what an object is and where it is in an image. Our examples show why night-time detection is challenging: some regions are very dark, while headlights and other local light sources remain bright. The boxes shown here are ground-truth annotations, not model predictions.

A model trained on daytime images therefore faces a change in the input distribution at night. We wanted to test whether modifying daytime images could help with this distribution shift.

## 2. Dataset and separation of roles | approximately 0:55–2:00

**Visual cue:** Show the report's data-partition table.

### Spoken script

We used BDD100K with ten foreground classes, including cars, pedestrians and traffic signs. We used its legacy per-image annotations and excluded dawn, dusk and undefined time-of-day labels.

The daytime training pool contained 33,120 images, and the night training pool contained 25,226. We reserved separate development sets containing 3,680 day images and 2,802 night images. The final evaluation used 3,929 night images from the official validation partition.

These sets have different purposes. Training images determine the parameter updates. Development images guide checkpoint selection. The final set measures performance after that selection.

One qualification is important: although the synthetic experiments used only daytime images for gradient updates, they still used labelled night development data to choose the checkpoint. They were therefore not completely independent of real night data.

## 3. Detector and transfer learning | approximately 2:00–3:10

**Visual cue:** Show the report's network section and loss equation.

### Spoken script

We used Faster R-CNN with a ResNet-50 Feature Pyramid Network backbone. Faster R-CNN is a two-stage detector. First, a region proposal network suggests candidate object regions. A second stage then predicts their classes and refines their bounding boxes.

The feature pyramid provides features at different scales, which is relevant when objects occupy different amounts of the image.

ResNet uses shortcut connections. A block adds a learned residual to its input, written as y equals F of x plus x. This lets the block learn a correction to its input and helps the optimisation of a deep network.

We started from COCO-pretrained weights and replaced the final predictor for our ten classes plus background. This is transfer learning: existing learned features provide a starting point for our task.

The training objective combines classification and bounding-box regression losses from both detector stages. Classification identifies objects; regression improves their positions. We need both to evaluate detection properly.

## 4. Four experiments | approximately 3:10–4:20

**Visual cue:** Show the training-configuration table and `lowlight_augmentation_examples.png`.

### Spoken script

Experiment A was the daytime baseline. B used simple low-light augmentation. C used a composite policy. D replaced half the daytime training images with real night images.

Every experiment used 33,120 images per epoch, the same architecture and optimiser, a batch size of four, and five epochs. This gives 41,400 training batches per experiment.

For B and C, the augmentation was applied with probability zero point eight on each training access. The remaining accesses retained the original image.

The simple policy reduced brightness and applied gamma darkening. For normalised intensity I, its approximate transformation is I prime equals b times I, raised to gamma. A brightness factor below one lowers intensity, while gamma above one darkens intermediate values further.

The composite policy also added colour variation, noise, and probabilistic blur and glare. Its name in the code is “realistic”, but that name does not establish that it accurately reproduces real night scenes.

## 5. What the budget controls | approximately 4:20–5:05

**Visual cue:** Show the annotation-count limitation in the report or README.

### Spoken script

Equal image counts do not mean equal annotation counts. The daytime manifest contains 658,455 bounding-box entries, whereas the mixed day-and-night manifest contains 599,957. The mixed set therefore has about eight point eight eight percent fewer entries.

These are manifest-level counts. The dataset loader subsequently checks classes, clips coordinates and rejects invalid boxes, so they are not verified counts of the final training targets.

Our comparison controls the image and epoch budgets, but it does not isolate illumination from differences in annotations, classes or scene composition. I would describe D as a practical reference under the same image budget.

## 6. Selection and evaluation | approximately 5:05–6:10

**Visual cue:** Show the metric definitions and selected-epoch column.

### Spoken script

After every epoch, we evaluated both development sets. We selected the checkpoint with the highest night-development mean average precision. All five epochs still ran; this was checkpoint selection rather than early stopping.

Intersection over union, or IoU, measures the overlap between a predicted box and its ground truth. It is the intersection area divided by the union area. A larger value means better localisation.

Average precision summarises the precision-recall relationship as detections are ranked by confidence. Precision is the proportion of detections that are correct; recall is the proportion of annotated objects that are found.

Our main score averages AP across classes and IoU thresholds from zero point five to zero point nine five. We also report mean average precision at IoU zero point five. The main score requires good performance under stricter localisation thresholds, so it is lower here.

## 7. Results and interpretation | approximately 6:10–7:40

**Visual cue:** Show the final-night result table.

### Spoken script

On the same final night set, the baseline achieved 15.99 percent mean average precision. Simple augmentation achieved 15.26 percent, and the composite policy achieved 14.06 percent. Neither policy improved the baseline in these runs.

The real day-and-night reference achieved 19.73 percent. Using the unrounded scores, that is an improvement of 3.75 percentage points over the baseline, or about 23.45 percent relative improvement. Percentage points and relative percentages describe different comparisons, so I would keep them separate.

The ordering was also the same at IoU zero point five and on the night development set.

The mixed model improved night performance but reduced the selected day-development score. I see that as a trade-off in this experiment. A smaller gap between day and night scores is not sufficient by itself: both scores could fall while the gap becomes smaller.

The class results add some detail. The mixed training improved nine of the ten class scores relative to the baseline. The composite policy improved person AP while reducing the overall score. This shows why one average cannot describe every detection behaviour.

For me, the main finding is that adding more image perturbations did not automatically make the augmentation more useful for our target data.

## 8. Learning curves and limitations | approximately 7:40–8:55

**Visual cue:** Show `training_diagnostics.pdf`; point to the baseline's first-epoch development peak.

### Spoken script

The training curves show decreasing loss, but decreasing training loss did not guarantee better night performance. The baseline's best night-development checkpoint was at epoch one, while the mixed model's was at epoch four.

This helped me understand why the training objective and the evaluation metric must be monitored separately. The network can continue fitting its training data without improving the target-domain score.

One possible explanation for the synthetic results is that strong darkening removes useful visual detail without reproducing the local lighting of real night images. However, the examples and scores do not prove that mechanism.

B and C also used different brightness and gamma ranges. We therefore cannot attribute their difference specifically to noise, blur or glare.

There are further limits: one random seed, one architecture, five epochs, legacy annotations and no estimated uncertainty. We did not perform a hyperparameter search. The scores support a conclusion about these experiments, but not a general claim that synthetic augmentation is ineffective.

## 9. Next experiment and conclusion | approximately 8:55–10:00

**Visual cue:** Return to the research question and highlight the final result comparison.

### Spoken script

My next experiment would keep the brightness and gamma settings fixed and change one additional augmentation component at a time. That would make the comparison easier to interpret.

I would also check the retained annotation and class distributions, repeat the runs with several seeds, and use only training and development data when choosing new settings. Any new final evaluation would need data that had remained separate from those decisions.

The practical lesson I take from this project is that augmentation should be judged by its effect on the target task, not by whether the transformed images look more complicated.

Under our tested settings, real night exposure improved detection, while the two synthetic policies did not. The project gives a clear result and a more focused question for the next experiment: which changes in image appearance actually help the detector preserve useful information at night?

Thank you.

## Pronunciation and delivery notes — do not read aloud

- **BDD100K:** “B-D-D one hundred K”.
- **Faster R-CNN:** “Faster R-C-N-N”.
- **ResNet-50:** “ResNet fifty”.
- **IoU:** “I-O-U”, after saying “intersection over union” once.
- **mAP:** Say “mean average precision” when introducing the score. Afterwards, “M-A-P” is acceptable.
- **3.75 percentage points:** Say “three point seven five percentage points”. Do not replace this with “three point seven five percent improvement”.
- The annotation totals are long numbers. Keep them visible and speak them slowly; the explanation matters more than memorising their digits.
- The recording should express your own understanding. Use the script as preparation and pause naturally to explain what you are pointing at.

## Evidence notes — not part of the speech

The numerical results come from `outputs/final_test/final_test_summary.csv` and the saved per-class JSON results. The selection rule and budget come from `src/train.py` and the experiment YAML files. Augmentation details come from `src/augmentations.py`. The annotation-count qualification follows `src/analyze_bdd100k.py` and `src/dataset.py`; the totals come from the two training manifests. The model and metric descriptions follow the supplied report, course sources and implemented pipeline. No new training or model evaluation is claimed in this script.

## Timing check — not part of the speech

The spoken paragraphs contain **1,297 written words**, counting hyphenated expressions and numerical strings as one word each. Reading the long numbers aloud expands their spoken length, so these estimates are only rehearsal guides.

| Delivery rate | Reading time before pauses |
| --- | --- |
| 125 words per minute | 10 minutes 23 seconds |
| 135 words per minute | 9 minutes 36 seconds |
| 140 words per minute | 9 minutes 16 seconds |

At approximately 135 words per minute, around twenty-five seconds of natural pauses and figure changes bring the video close to ten minutes. Do not rush the numerical comparisons to meet a timestamp. The supplied introductory lecture confirms that there is an individual discussion video; the ten-minute target here follows the requested recording length and is not presented as a verified course time limit.
