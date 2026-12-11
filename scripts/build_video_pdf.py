#!/usr/bin/env python3
"""Build the reading-copy PDF from the authoritative video Markdown.

Run from any directory:
    python scripts/build_video_pdf.py

This document-only helper requires ReportLab (``python -m pip install reportlab``).
It uses the Vera fonts bundled with ReportLab, so no system font installation is
needed. It neither imports the training code nor changes experiment results.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import re

try:
    import reportlab
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except ImportError as exc:
    raise SystemExit(
        "ReportLab is needed only for building this PDF. "
        "Install it with: python -m pip install reportlab"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "video" / "Individual_Discussion_Video.md"
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_suffix(".pdf")


def typography(text: str) -> str:
    """Use ordinary hyphens consistently without changing the source file."""
    return text.translate(str.maketrans({"\u2011": "-", "\u2013": "-", "\u2014": "-"}))


def inline(text: str) -> str:
    """Render the small, explicit Markdown subset used in the script."""
    escaped = html.escape(typography(text), quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(
        r"`(.+?)`", r'<font name="Courier" size="9.5">\1</font>', escaped
    )
    return escaped


def register_fonts() -> None:
    font_dir = Path(reportlab.__file__).resolve().parent / "fonts"
    pdfmetrics.registerFont(TTFont("VideoSans", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("VideoSans-Bold", str(font_dir / "VeraBd.ttf")))
    pdfmetrics.registerFont(TTFont("VideoSans-Italic", str(font_dir / "VeraIt.ttf")))
    pdfmetrics.registerFontFamily(
        "VideoSans",
        normal="VideoSans",
        bold="VideoSans-Bold",
        italic="VideoSans-Italic",
        boldItalic="VideoSans-Bold",
    )


def build_pdf(source: Path, output: Path) -> None:
    register_fonts()
    ink = colors.HexColor("#17212B")
    muted = colors.HexColor("#475665")
    accent = colors.HexColor("#15556A")
    body = ParagraphStyle(
        "Body",
        fontName="VideoSans",
        fontSize=11.5,
        leading=16,
        textColor=ink,
        spaceAfter=6,
        alignment=TA_LEFT,
        allowWidows=0,
        allowOrphans=0,
    )
    styles = {
        "body": body,
        "title": ParagraphStyle(
            "Title", parent=body, fontName="VideoSans-Bold", fontSize=22,
            leading=28, textColor=accent, spaceAfter=15, keepWithNext=True,
        ),
        "heading": ParagraphStyle(
            "Heading", parent=body, fontName="VideoSans-Bold", fontSize=14,
            leading=17.5, textColor=accent, spaceBefore=9, spaceAfter=6,
            keepWithNext=True,
        ),
        "cue": ParagraphStyle(
            "Cue", parent=body, fontSize=9.5, leading=13,
            textColor=muted, backColor=colors.HexColor("#EFF4F6"),
            borderPadding=6, spaceBefore=3, spaceAfter=8, keepWithNext=True,
        ),
        "label": ParagraphStyle(
            "SpokenLabel", parent=body, fontName="VideoSans-Bold", fontSize=9,
            leading=12, textColor=accent, spaceBefore=1, spaceAfter=6,
            keepWithNext=True,
        ),
        "notes": ParagraphStyle(
            "Notes", parent=body, fontSize=10.4, leading=14.5, textColor=muted,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=body, fontSize=10.4, leading=14.5,
            leftIndent=12, firstLineIndent=-10, textColor=muted, spaceAfter=8,
        ),
        "table": ParagraphStyle(
            "TableCell", parent=body, fontSize=10, leading=14, spaceAfter=0,
        ),
    }

    def page_decoration(canvas, doc):
        width, height = A4
        canvas.saveState()
        canvas.setFont("VideoSans", 8.5)
        canvas.setFillColor(muted)
        canvas.drawString(doc.leftMargin, height - 31, "GROUP 31 | INDIVIDUAL DISCUSSION")
        canvas.setStrokeColor(colors.HexColor("#CFD9DE"))
        canvas.line(doc.leftMargin, height - 38, width - doc.rightMargin, height - 38)
        canvas.drawString(doc.leftMargin, 27, "Mehdi Samanipour")
        canvas.drawRightString(width - doc.rightMargin, 27, str(doc.page))
        canvas.restoreState()

    # Pair sections deliberately so a speaker can move between topics without
    # repeatedly turning pages in the middle of a short section.
    page_start_sections = {"2", "4", "6", "8"}
    lines = source.read_text(encoding="utf-8").splitlines()
    story = []
    notes_mode = True
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["title"]))
            index += 1
            continue
        if line.startswith("## "):
            heading = line[3:]
            match = re.match(r"(\d+)\. ", heading)
            if match:
                notes_mode = False
                if match.group(1) in page_start_sections:
                    story.append(PageBreak())
            elif heading.startswith("Pronunciation"):
                notes_mode = True
                story.append(PageBreak())
            else:
                notes_mode = True
            if " | " in heading:
                name, timing = heading.split(" | ", 1)
                heading_html = inline(name) + '<br/><font size="9.5">' + inline(timing) + "</font>"
            else:
                heading_html = inline(heading)
            story.append(Paragraph(heading_html, styles["heading"]))
            index += 1
            continue
        if line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["label"]))
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                raw_cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[:\- ]+", cell) for cell in raw_cells):
                    rows.append([
                        Paragraph(inline(cell), styles["table"]) for cell in raw_cells
                    ])
                index += 1
            table = Table(rows, colWidths=[180, 295], hAlign="LEFT", repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F0F3")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#9BAFB9")),
                ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#CAD5DB")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.extend([Spacer(1, 3), table, Spacer(1, 11)])
            continue
        if line.startswith("- "):
            story.append(Paragraph("- " + inline(line[2:]), styles["bullet"]))
            index += 1
            continue
        paragraph_lines = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not lines[index].startswith(("#", "|", "- ")):
            paragraph_lines.append(lines[index].strip())
            index += 1
        if paragraph_lines[0].startswith("**Speaker:"):
            text = "<br/>".join(inline(item) for item in paragraph_lines)
            story.append(Paragraph(text, styles["notes"]))
        else:
            text = inline(" ".join(paragraph_lines))
            style = styles["cue"] if line.startswith("**Visual cue:") else styles["notes" if notes_mode else "body"]
            story.append(Paragraph(text, style))

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=54, rightMargin=54,
        topMargin=51, bottomMargin=47, title="Individual Discussion Video - Group 31",
        author="Mehdi Samanipour", subject="BDD100K low-light project: spoken script and recording notes",
    )
    doc.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)
    print(f"Created {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Markdown source does not exist: {args.source}")
    build_pdf(args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
