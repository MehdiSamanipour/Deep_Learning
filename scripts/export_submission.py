"""Export the reviewed Group 31 submission without raw data or checkpoint files.

Run from the full repository:
    python scripts/export_submission.py --output-dir ../Group31_Delivery

The report PDF and video PDF must already be built. This script only packages
reviewed files; it never trains a model or creates new experimental results.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parent.parent
ROOT_FILES = ("README.md", "requirements-lock.txt", ".gitignore", ".gitattributes")
DIRECTORIES = ("src", "configs", "outputs", "results", "docs", "report", "video", "scripts")
EXTENSIONS = {".py", ".md", ".txt", ".json", ".csv", ".yaml", ".yml", ".png", ".pdf", ".tex", ".ps1"}
FIXED_ZIP_TIME = (2026, 12, 11, 0, 0, 0)
LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def add_entry(archive, name, data):
    entry = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def build_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in sorted(entries.items()):
            add_entry(archive, name, data)
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"ZIP integrity failed: {path.name}")
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP paths")


def code_entries():
    selected = {name: (ROOT / name).read_bytes() for name in ROOT_FILES}
    for folder in DIRECTORIES:
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            relative = path.relative_to(ROOT)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            # Only the named deliverable is included; transient main.pdf is a build product.
            if relative.as_posix() == "report/main.pdf":
                continue
            data = path.read_bytes()
            require(not data.startswith(LFS_PREFIX), f"LFS pointer would enter the ZIP: {relative}")
            selected[relative.as_posix()] = data
    manifest = "sha256\tsize_bytes\tpath\n" + "".join(
        f"{digest(data)}\t{len(data)}\t{name}\n" for name, data in sorted(selected.items())
    )
    selected["PACKAGE_MANIFEST_SHA256.tsv"] = manifest.encode("utf-8")
    return selected


def current_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "Group31_Delivery")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    require(out != ROOT and ROOT not in out.parents,
            "Choose an output directory outside the repository to avoid recursive packaging.")
    out.mkdir(parents=True, exist_ok=True)

    required = (
        "report/Group31_Deep_Learning.pdf", "report/main.tex",
        "report/figures/day_vs_night_examples.png",
        "report/figures/lowlight_augmentation_examples.png",
        "report/figures/training_diagnostics.pdf",
        "video/Individual_Discussion_Video.md", "video/Individual_Discussion_Video.pdf",
        "scripts/Sync_Local_Project.ps1", "docs/reproducibility/checkpoint_manifest.json",
    )
    for name in required:
        require((ROOT / name).is_file(), f"Missing reviewed deliverable: {name}")

    # Recheck the real manifests and recorded metrics before accepting the export.
    audit_path = out / "submission_audit.json"
    import sys
    subprocess.run(
        [sys.executable, str(ROOT / "src/audit_submission.py"), "--output", str(audit_path)],
        cwd=ROOT, check=True,
    )
    code = code_entries()
    code_path = out / "Group31_Code.zip"
    build_zip(code_path, code)
    with zipfile.ZipFile(code_path) as archive:
        require(not any(name.endswith((".pth", ".pt", ".ckpt", ".onnx"))
                        for name in archive.namelist()), "Checkpoint file found in code ZIP")

    latex = {"main.tex": (ROOT / "report/main.tex").read_bytes(),
             "README.md": (ROOT / "report/README.md").read_bytes()}
    for path in sorted((ROOT / "report/figures").iterdir()):
        if path.is_file():
            latex[f"figures/{path.name}"] = path.read_bytes()
    latex_path = out / "Group31_LaTeX.zip"
    build_zip(latex_path, latex)

    copies = {
        "Group31_Deep_Learning.pdf": "report/Group31_Deep_Learning.pdf",
        "main.tex": "report/main.tex",
        "Individual_Discussion_Video.md": "video/Individual_Discussion_Video.md",
        "Individual_Discussion_Video.pdf": "video/Individual_Discussion_Video.pdf",
        "Sync_Local_Project.ps1": "scripts/Sync_Local_Project.ps1",
    }
    for name, source in copies.items():
        (out / name).write_bytes((ROOT / source).read_bytes())

    release = {
        "project": "Group 31 BDD100K Low-Light",
        "repository": "https://github.com/MehdiSamanipour/Deep_Learning",
        "branch": "main",
        "repository_commit": current_commit(),
        "review_source_snapshot": "678457441e9648a5b868ef3c202ec059dab511e7",
        "code_files_including_manifest": len(code),
        "code_zip_excludes": ["raw BDD100K images", "raw annotation JSON files",
                              "checkpoint binaries and LFS pointers", "virtual environment",
                              ".git history", "third-party course PDFs"],
        "validation_scope": "Recorded-file audit and document/package validation; no model training or inference.",
        "spoken_video_words": 1297,
    }
    (out / "RELEASE_INFO.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    readme = """# Group 31 final delivery

## Files

- `Group31_Deep_Learning.pdf`: the revised English report, three body pages plus references.
- `Group31_Code.zip`: source code, configurations, split manifests, all available recorded results, figures, report/video sources and reproducibility notes.
- `Group31_LaTeX.zip`: upload-ready Overleaf project with `main.tex` and all three original figures.
- `main.tex`: the same complete LaTeX source as in the LaTeX archive; it needs the accompanying figures to compile.
- `Individual_Discussion_Video.pdf` and `.md`: the full English speaking script, figure cues and timing notes. The spoken part has 1,297 written words, approximately ten minutes with natural pauses.
- `Sync_Local_Project.ps1`: update the existing Windows project from GitHub while retaining local changes in a stash.
- `submission_audit.json`: the audit of actual manifests, split identifiers and saved results.
- `RELEASE_INFO.json`: repository revision and export scope.
- `SHA256SUMS.txt`: checksums of the files in this outer bundle, excluding the checksum file itself.

## Using the files

The report PDF and code ZIP are separate submission artifacts. The outer ZIP is a convenient delivery bundle; it is not evidence that Brightspace accepts a single combined upload. The supplied lecture identifies the group report and individual discussion video but refers detailed submission rules to Brightspace. The video itself still needs to be recorded by the student.

For Overleaf, upload `Group31_LaTeX.zip` and compile `main.tex`. The supplied PDF already has the requested final filename.

Run `Sync_Local_Project.ps1` in PowerShell, or read its commands before applying them in the VS Code terminal. Its default project path is `C:\\Users\\Sam\\Documents\\deep_learning\\BDD100K_LowLight`. It accepts a different path with `-ProjectPath`. The script permits only a fast-forward of `main` from the expected repository. It saves tracked and untracked changes in a local stash and leaves that stash available for review. It does not automatically reapply the previous changes. Raw dataset files and environments are excluded by the repository's existing ignore rules.

## What the archive can verify

From an extracted code ZIP, `python src/audit_submission.py` runs with Python's standard library. The saved metrics can also be inspected and used to redraw result plots. Training and final detector evaluation additionally require the original data, annotation JSON files, actual model checkpoint payloads and a compatible environment. Checkpoint identities and retrieval instructions are documented in the code ZIP; no LFS pointer is presented as a trained model.

The scientific correction distinguishes 658,455 daytime versus 599,957 mixed-set manifest bounding-box entries (8.88% fewer) from the valid targets retained by the loader. The image and epoch budgets are equal; the annotation and scene distributions are not. Existing experimental values were preserved.
"""
    (out / "README_DELIVERY.md").write_text(readme, encoding="utf-8")

    names = ["Group31_Code.zip", "Group31_LaTeX.zip", *copies,
             "submission_audit.json", "RELEASE_INFO.json", "README_DELIVERY.md"]
    outer = {name: (out / name).read_bytes() for name in names}
    checksums = "".join(f"{digest(data)}  {name}\n" for name, data in sorted(outer.items()))
    outer["SHA256SUMS.txt"] = checksums.encode("utf-8")
    (out / "SHA256SUMS.txt").write_text(checksums, encoding="utf-8")
    final = out / "Group31_Final_Submission.zip"
    build_zip(final, outer)
    print(json.dumps({"file": str(final), "bytes": final.stat().st_size,
                      "sha256": digest(final.read_bytes()), "code_files": len(code),
                      "repository_commit": release["repository_commit"]}, indent=2))


if __name__ == "__main__":
    main()
