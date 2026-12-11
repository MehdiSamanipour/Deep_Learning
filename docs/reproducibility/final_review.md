# Final submission review

Reviewed on 11 December 2026 against the supplied report, course sources and repository snapshot `678457441e9648a5b868ef3c202ec059dab511e7`.

## Scientific changes

The report now identifies the controlled budget as images and epochs. The CSV totals are 658,455 daytime bounding-box entries and 599,957 mixed-set entries, a difference of 58,498 or 8.88% of the daytime total. Those are manifest counts before class filtering, clipping and invalid-box removal. The exact valid target totals remain unverified without raw annotations and image dimensions.

The detector description distinguishes the previously recorded architecture audit from an inspection of historical checkpoint contents. The metric explanation separates the lecture's AP-area formula from the COCO backend that produced the saved scores. The report and video both state that A–C use labelled night development data for checkpoint selection even though gradient updates use daytime images only.

The final table, chosen epochs, class comparisons, small-object scores and learning-curve statements were checked against the actual saved results. The improvements for D over A are calculated before rounding: 3.749366 percentage points in mAP at IoU 0.50:0.95, 23.454673% relative improvement, and 7.821628 percentage points at IoU 0.50. The report correctly displays these as 3.75 pp, 23.45% and 7.82 pp.

The conclusion remains limited to the four recorded single-seed runs. The comparison does not establish a causal effect of a particular augmentation component, an annotation-matched experiment, uncertainty across seeds or a general failure of synthetic augmentation.

## Completed checks

- Parsed all Python source files for syntax without importing unavailable training dependencies.
- Ran the standard-library submission audit on the actual manifests and saved histories/results.
- Checked annotation totals, duplicate identifiers, split-identifier overlap, mixed-set membership and the selected epochs A1, B5, C3 and D4.
- Compared final JSON values with the summary CSV and mirrored result files.
- Compiled the full LaTeX document with Tectonic and inspected the four rendered pages, equations, tables, figure captions and references.
- Checked that the complete video reading copy contains the nine spoken sections and all 41 spoken paragraphs. The spoken text contains 1,297 written words; numeric strings take longer to speak than their written word count suggests.
- Exported the code and LaTeX archives, checked ZIP integrity and checksums, and ran the recorded-file audit again from an extracted code ZIP.
- Reviewed Git changes to keep existing model code, experiment configurations, recorded metrics and original figures unchanged.

The corresponding audit data are in [submission_audit.json](submission_audit.json). Course locators are in [course_source_audit.md](course_source_audit.md), and checkpoint identities are in [checkpoint_manifest.json](checkpoint_manifest.json).

## Limits of this review

Training, detector inference and original checkpoint payloads were not rerun or loaded during this revision. The raw images and per-image annotation JSON files are not included. No model result was regenerated or substituted. A passed recorded-file audit establishes consistency of the available records, not independent reproduction of model predictions.

The PowerShell synchronization helper was reviewed but was not executed on the student's Windows computer. It stops on a wrong repository, a different branch or diverged local commits instead of discarding work. Local changes are kept in a stash and are not automatically reapplied.

The supplied lecture refers detailed report/video submission rules to Brightspace. No available authoritative instruction establishes an exact page limit, required AI-declaration wording or ten-minute rule. The requested PDF filename and video length have been followed; detailed portal requirements remain separate from this scientific and file-level review.
