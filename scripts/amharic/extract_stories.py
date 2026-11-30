"""
Extract Amharic story text and attribution from StoryWeaver / African Storybook PDFs.

    python extract_stories.py pdfs extracted

Put the story PDFs in one folder: books downloaded from StoryWeaver, and story pages of
Storybooks African Languages printed to PDF. The two layouts are recognised automatically.
Requires poppler's `pdftotext` on PATH (apt: poppler-utils, brew: poppler).

Output (default out_dir = <pdf_dir>/extracted):
    <story>.txt     clean story text, one paragraph per page, boilerplate removed
    sources.csv     title, author, illustrator, translator, level, license,
                    original_title, copyright holder, site, source file, n_pages, n_chars

A PDF that holds its text as images yields an empty .txt; use transcribe_screenshots.py for those.
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

GEEZ = re.compile(r"[ሀ-፿]")

# ---------------------------------------------------------------- helpers
def pdf_to_text(pdf: Path) -> str:
    return subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"],
        capture_output=True, text=True, check=True,
    ).stdout


def grab(pattern: str, text: str, flags=re.S) -> str:
    m = re.search(pattern, text, flags)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def parse_metadata(text: str) -> dict:
    head = text[:1500]
    meta = {
        "title": "",
        "author": grab(r"Authors?:\s*(.+?)\n", head),
        "illustrator": grab(r"Illustrators?:\s*(.+?)\n", head),
        "translator": grab(r"Translators?:\s*(.+?)\n", head),
        "level": grab(r"This is a (Level \d)", text),
        "license": grab(r"Released\s+under\s+(CC[\w\s\-.]+?)\s+license", text) or grab(r"(CC[\s\-]?BY[\s\-\d.]*)", text),
        "original_title": grab(r"Based on Original story:\s*'([^']+)'", text),
        "copyright": grab(r"The © for this (?:translation|story) lies with ([^,]+),\s*(\d{4})", text),
    }
    for line in text.splitlines():
        line = line.strip()
        if line and GEEZ.search(line):
            meta["title"] = line
            break
    meta["is_translation"] = "yes" if meta["translator"] or meta["original_title"] else "no"
    return meta


def is_asb(text: str) -> bool:
    """Storybooks African Languages page printed to PDF."""
    return "Storybooks" in text[:400] or "Back to stories list" in text


def parse_metadata_asb(text: str) -> dict:
    meta = {
        "title": "",
        "author": grab(r"Written by:\s*(.+?)\s{2,}", text) or grab(r"Written by:\s*(.+?)\n", text),
        "illustrator": grab(r"Illustrated by:\s*(.+?)\s{2,}", text) or grab(r"Illustrated by:\s*(.+?)\n", text),
        "translator": grab(r"Translated by:\s*(.+?)\s{2,}", text) or grab(r"Translated by:\s*(.+?)\n", text),
        "level": grab(r"Level:\s*(Level \d)", text),
        "license": grab(r"licensed under a Creative Commons\s+(.+?)\s+License", text),
        "original_title": grab(r"Source:\s*(.+?)\s+from African Storybook", text),
        "copyright": "African Storybook",
    }
    for line in text.splitlines():
        line = line.strip()
        if line and GEEZ.search(line):
            meta["title"] = line
            break
    meta["is_translation"] = "yes"          # every ASB story is a translation of an English original
    return meta


def clean_story_asb(text: str, title: str = "") -> list[str]:
    """Story lines are the Ge'ez lines between the header block and 'Written by:'."""
    cut = re.search(r"Written by:", text)
    body = text[: cut.start()] if cut else text
    pages = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or not GEEZ.search(line) or line == title:
            continue
        line = re.sub(r"[\uE000-\uF8FF]", "", line)          # icon glyphs from the web page
        pages.append(re.sub(r"\s+", " ", line).strip())
    return pages


def clean_story(text: str, title: str = "") -> list[str]:
    """Return story pages as a list of paragraphs, boilerplate removed."""
    # cut at the first attribution block
    cut = re.search(r"This book was made possible|Story Attribution:|Attribution", text)
    body = text[: cut.start()] if cut else text
    lines = body.splitlines()
    # drop metadata lines and page counters
    skip = re.compile(r"^(Authors?|Illustrators?|Translators?):|^\s*\d+/\d+\s*$|^\s*$")
    pages, cur = [], []
    for raw in lines:
        line = raw.strip()
        if re.fullmatch(r"\d+/\d+", line):          # page marker ends a page
            if cur:
                pages.append(" ".join(cur)); cur = []
            continue
        if skip.match(line) or not GEEZ.search(line):
            continue
        cur.append(line)
    if cur:
        pages.append(" ".join(cur))
    # the cover title is either its own short "page" or glued to the first page
    if pages:
        if title and pages[0].startswith(title):
            # strip the glued cover title; drop the page only if nothing else was on it
            pages[0] = pages[0][len(title):].strip()
            if not pages[0]:
                pages = pages[1:]
        elif len(pages[0]) < 40 and len(pages) > 1:
            pages = pages[1:]
    return pages


# ---------------------------------------------------------------- main
def main(pdf_dir: str, out_dir: str | None = None):
    if not shutil.which("pdftotext"):
        sys.exit("pdftotext not found; install poppler (apt: poppler-utils, brew: poppler)")
    pdf_dir = Path(pdf_dir)
    out = Path(out_dir) if out_dir else pdf_dir / "extracted"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        text = pdf_to_text(pdf)
        if is_asb(text):
            meta = parse_metadata_asb(text)
            pages = clean_story_asb(text, meta["title"])
            meta["site"] = "storybooksafricanlanguages"
        else:
            meta = parse_metadata(text)
            pages = clean_story(text, meta["title"])
            meta["site"] = "storyweaver"
        story = "\n\n".join(pages)
        (out / f"{pdf.stem}.txt").write_text(story, encoding="utf-8")
        rows.append({**meta, "source_file": pdf.name, "n_pages": len(pages), "n_chars": len(story)})
        flag = "T" if meta["is_translation"] == "yes" else "O"
        print(f"[{flag}] {pdf.name:40s} {meta['level'] or '?':8s} {len(pages):3d} pages {len(story):5d} chars  {meta['title']}")

    fields = ["title", "author", "illustrator", "translator", "is_translation", "original_title",
              "level", "license", "copyright", "site", "source_file", "n_pages", "n_chars"]
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    n_orig = sum(r["is_translation"] == "no" for r in rows)
    print(f"\n{len(rows)} stories, {n_orig} originals, {len(rows)-n_orig} translations")
    print(f"total chars: {sum(r['n_chars'] for r in rows):,}")
    print(f"wrote {out}/sources.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf_dir", help="folder of story PDFs")
    ap.add_argument("out_dir", nargs="?", help="output folder (default: <pdf_dir>/extracted)")
    a = ap.parse_args()
    main(a.pdf_dir, a.out_dir)
