"""
Transcribe Amharic story screenshots with Gemini (OpenAI-compatible endpoint).

For stories whose pages are images, so extract_stories.py finds no text in them.

    export GEMINI_API_KEY=...
    python transcribe_screenshots.py screenshots extracted

    # any other OpenAI-compatible endpoint (used only when GEMINI_API_KEY is not set):
    export OPENAI_BASE_URL=https://<host>/v1 OPENAI_API_KEY=...

Input:
    <shot_dir>/<story>/*.png|jpg|jpeg|webp     one folder per story, one image per page, read in name order
Output:
    <out_dir>/<story>.txt         one paragraph per page
    <out_dir>/transcripts.csv     story_slug, n_pages, n_chars, pages_flagged

pages_flagged counts pages that failed or contain a word the model marked as unreadable with [?].
Check those pages by hand.
"""

import argparse
import base64
import csv
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit
from openai import OpenAI

MODEL = "gemini-3.8-flash"
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}

PROMPT = """This is a screenshot of one page of an Amharic children's picture book.
Transcribe the Amharic story text on this page exactly as written, in Ge'ez (Fidel) script.
Rules:
- Output only the story text. Do not include page numbers, UI elements, menus, English/French labels, author credits, or captions that are not part of the story.
- Keep the original punctuation (።, ፡፡, ፣, ?, !, «»).
- Do not translate, correct, or add anything.
- If the page has no story text (cover, credits, blank), output exactly: [NO TEXT]
- If any word is unreadable, write it as best you can and append [?] after it."""


def client_from_env() -> OpenAI:
    # Same rule as generate_stories.py: GEMINI_API_KEY first, then OPENAI_BASE_URL + OPENAI_API_KEY.
    other = os.environ.get("OPENAI_BASE_URL")
    if os.environ.get("GEMINI_API_KEY"):
        print("endpoint: Gemini API (GEMINI_API_KEY)" + ("; OPENAI_BASE_URL is set but not used" if other else ""))
        return OpenAI(api_key=os.environ["GEMINI_API_KEY"],
                      base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    if other and os.environ.get("OPENAI_API_KEY"):
        u = urlsplit(other)
        print(f"endpoint: {u.scheme}://{u.hostname}{u.path} (OPENAI_BASE_URL)")
        return OpenAI()
    sys.exit("set GEMINI_API_KEY (or OPENAI_BASE_URL and OPENAI_API_KEY for another OpenAI-compatible endpoint)")


def transcribe(client: OpenAI, model: str, img: Path) -> str:
    mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img.read_bytes()).decode()
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ]}],
                max_tokens=2000,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"    retry {attempt+1} on {img.name}: {str(e)[:80]}")
            time.sleep(5 * (attempt + 1))
    return "[ERROR]"


def main(shot_dir: str, out_dir: str, model: str = MODEL):
    client = client_from_env()
    shot_dir, out = Path(shot_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for story in sorted(p for p in shot_dir.iterdir() if p.is_dir()):
        imgs = sorted(p for p in story.iterdir() if p.suffix.lower() in IMG_EXT)
        if not imgs:
            continue
        print(f"{story.name}: {len(imgs)} pages")
        pages, flagged = [], 0
        for img in imgs:
            text = transcribe(client, model, img)
            if text in ("[NO TEXT]", "[ERROR]"):
                if text == "[ERROR]":
                    flagged += 1
                continue
            if "[?]" in text:
                flagged += 1
            pages.append(" ".join(text.split()))
            time.sleep(1)
        body = "\n\n".join(pages)
        (out / f"{story.name}.txt").write_text(body, encoding="utf-8")
        rows.append({"story_slug": story.name, "n_pages": len(pages), "n_chars": len(body), "pages_flagged": flagged})
        print(f"    -> {len(pages)} text pages, {len(body)} chars, {flagged} flagged")

    with open(out / "transcripts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["story_slug", "n_pages", "n_chars", "pages_flagged"])
        w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} stories transcribed -> {out}/transcripts.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot_dir", help="folder with one sub-folder of page images per story")
    ap.add_argument("out_dir", help="output folder")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    main(a.shot_dir, a.out_dir, a.model)
