# Report source

`main.tex` is the complete English report source. The bibliography is included in that file. The three original figure filenames and all report labels are preserved in `figures/`.

The compiled deliverable is `Group31_Deep_Learning.pdf`: three pages of report text and figures, followed by one reference page.

## Overleaf

Upload `Group31_LaTeX.zip` as a new project and select `main.tex` as the main document. Compile with pdfLaTeX or XeLaTeX. If Overleaf downloads the output as `main.pdf`, rename the downloaded copy to `Group31_Deep_Learning.pdf`.

## Local compilation

From this directory, with a complete TeX installation:

```text
latexmk -pdf -jobname=Group31_Deep_Learning -interaction=nonstopmode -halt-on-error main.tex
```

The delivered PDF was compiled with Tectonic, which uses XeTeX, and checked visually. The equivalent Tectonic command is:

```text
tectonic -X compile main.tex --outdir . --keep-logs
```

That command writes `main.pdf`; rename that output to the required deliverable filename. Tectonic was the compiler used for the delivered PDF.

## Evidence and scope

The reported numbers come from the saved project histories, evaluation JSON files and split manifests. Training and detector inference were not repeated during this revision. The annotation count explanation, source references and checks are described in `../docs/reproducibility/`.

The supplied lecture identifies a group report and individual discussion video but refers detailed submission rules to Brightspace. The filename and approximate video duration follow the student's requested deliverables; the page count preserves the previous report structure.
