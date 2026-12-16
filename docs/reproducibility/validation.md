# Validating a checkout

Run these commands at the project root. They leave the archived audit, model weights and historical metrics in place.

```powershell
python src/audit_submission.py
python -m unittest discover -s tests -v
```

The current audit writes `outputs/review/submission_audit.json`. It checks filenames as well as partition identifiers, mixed-set membership and metadata, image counts, the sum of loss terms, both development domains for each epoch, mirrored records, and the final mean across classes. Identical scenes with different filenames can remain. Consistency of saved metrics cannot establish performance on unseen data.

Use final-night mean average precision across IoU thresholds 0.50 through 0.95 as the primary endpoint. Use the day minus night development gap only as a secondary comparison. A smaller gap can follow from worse daytime scores. Comparing the final training epoch with the development-selected epoch tests sensitivity to selection on the development data. Only the selected checkpoints have archived final evaluations.

The training policy belongs under `data.augmentation`. The loader accepts the original no-augmentation metadata for the baseline and mixed configurations. The composite policy clips after channel scaling before adding noise. The illustration scripts resolve image names from the local data root, and the augmentation illustration now seeds both Python and PyTorch.

## Optional model checks

Load original checkpoints only after verifying the actual LFS files. Use an unused output path for each new evaluation. The original plots continue to read the archived metrics.

```powershell
python src/audit_submission.py --check-checkpoints
python src/audit_checkpoints.py
python src/final_evaluate.py --output-dir outputs/reevaluation/run_01
```

A fresh training run requires an empty output directory. Resuming requires the matching last and selected checkpoints, configuration and history. Restarting changes the random sequence. See the [extension protocol](extended_study.md) for controlled comparisons and local diagnostics. No follow-up result is implied by these instructions.
