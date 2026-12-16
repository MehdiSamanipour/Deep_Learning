# Follow-up protocol: six limitations

The original four-run report, figures, results and checkpoints remain historical records. This is a new, prespecified extension; no new model has been trained or evaluated in the editing environment. Raw BDD100K images/labels and a suitable CUDA environment are required. The exact counts of retained targets, prediction-error figures, cross-seed intervals and second-architecture results remain unmeasured until the corresponding commands succeed.

## Design

1. **Independent training runs:** seeds 42, 43, 44, 45, 46, with fixed manifests, architecture, optimiser, five epochs, batch size and the existing checkpoint-selection rule. All five seeds are newly trained in the isolated follow-up directory, including 42; do not combine historical seed 42 with new runs. The seed varies model initialisation, data order and random augmentation, not dataset membership. Pair seeds for comparisons. GPU operations may remain nondeterministic.
2. **Confidence intervals:** for complete five-seed groups report sample mean and sample SD of mAP in percentage units, plus mean ± t(0.975,4) SD/sqrt(5), where t=2.776445. For a contrast, use the five within-seed differences and the same formula. This is an explicitly chosen statistical follow-up, not a formula attributed to course slides. Small-sample t intervals rely on approximately normal independent seed-level scores/differences; they are descriptive and conditional on the fixed evaluation set. No interval from five epochs; no significance claim or multiple-comparison adjustment. The original final-night set has already been inspected; reused-set comparisons are exploratory, not a new independent test. Do not tune from these scores; confirm on a separate unseen dataset if available.
3. **Retained training targets:** use the unchanged dataset loader's _build_target and the actual JPEG dimensions and JSON annotations. Audit both training manifests and the official validation night subset for total targets, per-class counts, crowd targets, mean count, empty images and non-crowd class counts. The final subset is used only to describe support for the recorded scores. The counts measure loader targets before detector-internal resizing/proposal sampling; they are not the number of sampled proposals.
4. **Prediction errors:** fixed random-order sample (seed 42) of eight non-crowd night-development images, common to A–D, using existing selected checkpoints. One-to-one greedy same-class matching at IoU >= 0.50 for scores >= 0.50. Blue TP, red FP, dashed orange missed ground truth. These are illustrative diagnostics, not the COCO evaluator's full matching algorithm, not representative error-rate estimates. The threshold is chosen before inspecting figures.
5. **Architecture:** repeat A–D with COCO-pretrained Faster R-CNN MobileNetV3-Large FPN, versus the original ResNet-50 FPN. Both are Faster R-CNN models, not a cross-detector-family comparison. Keep inputs, nominal training budget and evaluation settings matched. Backbone, pretrained parameters and model-specific defaults may differ; compare complete configured detectors, not a causal isolation of architecture alone.
6. **Ablations:** original C is the reference. Remove noise, blur or glare one at a time; keep original C brightness/gamma distributions, colour policy and other settings. This leave-one-component-out design estimates conditional contributions, not interactions. Disabling an operation can change random draws despite matched seed; distributions remain matched, not identical per-image realizations.

### Additional controls

The original 55-run protocol remains available. A separate `controls` group adds 20 five-epoch runs across the same seeds. `C_no_color` omits channel scaling only. `B_c_b` uses C’s brightness range with B’s gamma range. `B_c_gamma` changes only gamma. `B_c_both` uses both C ranges without extra effects. Compare each simple variant with B, and C with `B_c_both` to quantify the bundle of extra effects at matched darkening distributions. These settings match the sampled ranges, without guaranteeing equal image luminance after all effects. The fixed-epoch comparison in the README is a separate check on the original development histories.

### Image intensity diagnostic

The optional intensity check samples 256 images without replacement from each training pool using seed 42. For each daytime image it forces B and C on once, separately, and records the mean of all normalized RGB values before the model resizes the image. Real night images are unpaired. The measure describes global intensity, without accounting for spatial lighting, perceived brightness or visibility of individual objects. It uses no development or final images.

## Run on your local GPU

Activate the existing working environment first. Run from the repository root.

    python src/extension_diagnostics.py targets
    python src/extension_diagnostics.py intensity
    python src/extension_diagnostics.py visualize
    python src/extended_study.py prepare --group primary
    python src/extended_study.py prepare --group ablation
    python src/extended_study.py prepare --group architecture
    python src/extended_study.py prepare --group controls

For an incremental run, train and evaluate one seed or all five seeds for each group:

    python src/extended_study.py train --group primary --seed 42
    python src/extended_study.py evaluate --group primary --seed 42
    python src/extended_study.py train --group primary
    python src/extended_study.py evaluate --group primary
    python src/extended_study.py train --group ablation
    python src/extended_study.py evaluate --group ablation
    python src/extended_study.py train --group architecture
    python src/extended_study.py evaluate --group architecture
    python src/extended_study.py train --group controls
    python src/extended_study.py evaluate --group controls
    python src/extended_study.py summarize

The combined plan includes 75 five-epoch training runs (20 primary, 15 ablation, 20 architecture and 20 optional controls), so it can require substantial GPU time and storage. Commands are sequential; do not start all groups in parallel on a small GPU. Existing completed runs are skipped; incomplete runs stop rather than overwrite. Pass `--resume-incomplete` to the train command to continue matching partial runs after both checkpoint files and their history pass validation; interrupted stochastic runs are not identical to uninterrupted runs. Preserve partial runs if restarting. Original experiments are never overwritten.

All new results are in outputs/extended_study/ (ignored by Git to protect local checkpoint storage). Review summary.json, retained_targets.json, prediction_errors/audit.json and the actual figures before using them in the report. summarize writes extended_results.tex with only complete five-seed groups and paired contrasts, plus measured loader counts when available and an optional first fixed diagnostic image. Review all outputs, copy extended_results.tex to report/extended_results.tex, and copy prediction_errors/*.png into report/figures/extended/ if those images have been reviewed. If you maintain a local LaTeX report, include the reviewed supplement there. No report source or publishing script is required by the public code. No qualitative conclusion is generated from the images automatically. No fabricated numbers or missing-run placeholders are presented as measured results. Keep the original three-page report separate until the follow-up is complete and the allowed submission length is verified.

The new design uses the existing training and evaluation pipeline and course terminology. The statistical interval, MobileNet comparison and leave-one-out protocol are additional experimental design decisions, not claimed to be prescribed by the professor. Original references remain those in the supplied report.
