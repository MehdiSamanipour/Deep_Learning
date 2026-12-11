# Course sources and report checks

This note records which supplied course materials support the report. Source files were read during the final review on 11 December 2026. The notes below paraphrase their relevant content. The supplied PDFs are not redistributed in the code archive.

## Verified sources

| Source as supplied | Verified section or page | Connection to the report |
| --- | --- | --- |
| `259ef641a25629faca36635ae9653050.pdf`: Mehdi Rafiei, *Convolutional Neural Networks 2: Deep CNNs* | Author on PDF p2; IoU p33; detection metrics pp39–45; Faster R-CNN p53 | IoU equation, precision and recall, confidence ranking, interpolated AP, the mean over classes, and the two-stage detector with an RPN |
| `Dive-into-Deep-Learning-pytorch.pdf`: Alexander J Smola, *Dive into Deep Learning*, second edition, version 2026.12.02 | Section 2.6.3.1, printed p122 / PDF p201 | Training fits parameters; validation selects models; final testing is separate from tuning |
| Same textbook | Section 3.6, printed p182 / PDF p261 | Changes between training and deployment distributions |
| Same textbook | Section 20.1, printed p1767 onward / PDF p1846 onward | Image augmentation, including brightness and colour changes |
| Same textbook | Sections 20.2 and 20.2.1, printed pp1776–1777 / PDF pp1855–1856 | Transfer from a source model; replace the output layer and adapt the representation to target categories |
| Same textbook | Section 20.8.3, printed pp1822–1823 / PDF pp1901–1902 | Faster R-CNN, region proposals and joint classification and box-prediction objectives |
| Same textbook | Section 13.4.2, printed p1018 / PDF p1097 | Mixed precision uses lower precision for selected computations while retaining higher precision where needed |
| `w62.pdf`: *Transfer Learning* | PDF p24, "Simplest Version"; pp25–26, "Example Usage" | Freezing early layers, replacing the prediction layer and optionally training more of the network |
| `1512.03385v1.pdf`: He, Zhang, Ren and Sun, *Deep Residual Learning for Image Recognition* | Section 3.2, equation (1), printed/PDF p3 | Residual mapping plus an identity shortcut when dimensions match |
| Same ResNet paper | Appendix A, "MS COCO", printed/PDF p10 | Distinction between mAP at IoU 0.50 and standard COCO mAP over 0.50:0.05:0.95 |
| `1803.09820v2.pdf`: Leslie N. Smith, *A Disciplined Approach to Neural Network Hyper-Parameters: Part 1* | Abstract and introduction p1; Section 4 onward p6 | Learning rate, batch size, momentum and weight decay interact; this does not establish that the project's chosen settings are optimal |
| `CS231n Deep Learning for Computer Vision(2).pdf`: Stanford CS231n, *Learning* | "Babysitting the learning process", pp5–7; "Parameter updates", pp8–9 | Interpret training loss together with validation behaviour; explain the use of momentum |
| `1805.04687v2.pdf`: Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning* | Section 3.2 p3; Section 4.1 p6 | Bounding-box detection annotations and driving-domain diversity; the project's split counts come from its manifests, not the paper's tables |

The older supplied `d2l-en.pdf` is a different edition. Its section numbers must not be substituted for the second-edition locators above.

## Formula and implementation checks

The identity-shortcut residual equation is valid only when the input and residual have matching dimensions. The report states this condition. The ResNet source describes a projection shortcut for other dimensions, but the report does not need to derive a different block.

The four-part loss is an implementation statement: the training code sums the detector's two classification and two box-regression losses. The textbook supports the joint RPN and detection objectives. These explanations do not imply that the short report specifies every internal loss normalization in the framework.

The augmentation equation is the project's own policy. Its brightness and gamma ranges, probabilities and extra perturbations are taken from `src/augmentations.py`, not prescribed by the course. The continuous intensity expression ignores intermediate 8-bit rounding, as stated in the report. Because the policy changes pixel values without geometrically moving objects, it leaves box coordinates unchanged.

The lecture's interpolated precision and AP-area equations explain the metric. The recorded scores come from `src/evaluate.py`, which uses TorchMetrics `MeanAveragePrecision` with the `faster_coco_eval` backend. The report distinguishes that numerical computation from the lecture's area-sum explanation. The supplied ResNet paper verifies the COCO IoU-threshold range. The report does not claim that its hand-written sum reproduces the backend's complete interpolation and matching procedure.

Architecture choice, trainable-parameter counts, frozen layers, optimizer settings, confidence threshold, image resizing and the nominal training budget are grounded in the project implementation and its recorded audit notes. They are not experimental measurements taken from lecture slides. The parameter audit is not proof of historical checkpoint contents.

The comparison matches images per epoch and the nominal number of training batches. It does not match the number of annotations, object-class composition, scene composition or elapsed training time. The 658,455 and 599,957 annotation totals are sums of manifest `num_objects`, before target filtering and invalid-box removal. See [annotation_audit.md](annotation_audit.md) for the calculation and its limits.

The reported results remain descriptive comparisons of the existing runs. No new training run, checkpoint inference, hyperparameter search, confidence interval or significance test was performed during this documentation review.

## Assignment requirements that were available

The supplied `w13_3.pdf`, PDF p9, lists a group pitch, a group report and an individual discussion video. PDF p10 refers students to Brightspace for detailed final-project information. PDF p11 contains only the Brightspace transition slide.

The retrieved course materials do not state a report page limit, an exact video duration, a submission filename convention, AI declaration wording or a required individual-contribution statement. The current report preserves the established three-page body plus references. The filename `Group31_Deep_Learning.pdf` and the approximately ten-minute English video script follow the student's explicit requested deliverables. These choices do not independently verify every current Brightspace submission rule.

The supplied `final_project.pdf` was identified as a 2021 example report, *Explainable fake news detection*. It was not treated as an assignment statement or used as a source of project methods or results.

## Final conceptual review

The revised report distinguishes observations from possible explanations, development selection from final testing, image budget from annotation count, and architecture inspection from historical checkpoint validation. It does not claim that a lower training loss proves better night-time generalisation, that the real-night reference is an upper bound, or that the tested augmentation result applies to all augmentation policies.

The individual discussion script explains the student's understanding and assessment of the group project. It should not be used to claim an unverified division of work between group members.
