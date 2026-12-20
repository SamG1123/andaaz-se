#!/usr/bin/env python3
"""The recipe as cookbook pages: one PDF in English and a separate one in Hindi, never mixed.

Reads recipe.json (English) and recipe_hi.json (Hindi, from make_recipe.py) in the clip's folder, takes a photo
of the finished dish from the end of the video, lays each language out as a cookbook page and prints it to PDF
with Chrome or Edge (they shape Hindi correctly).

Each page has the photo, the ingredients (grouped when the dish has parts), the method in numbered steps with the
heat and what to look for, short tips, and the amounts still to check with her. Small marks show amounts that
did not come from her words: † filled in from a typical recipe, ~ estimated from her hands, ◦ seen in the video.

Output in the clip's folder: cookbook_en.pdf, cookbook_hi.pdf (and the .html they are printed from), cover.jpg.

Example:
  python scripts/make_cookbook.py out/recipe1 --video out/recipe1/recipe1_steady.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from html import escape
from pathlib import Path

LABELS = {
    "en": {"lang": "en", "ingredients": "Ingredients", "method": "Method", "tips": "Tips",
           "check": "To check with her", "look": "Look for:", "heat": "Heat",
           "levels": {"off": "off", "low": "low", "medium": "medium", "high": "high"},
           "marks": {"filled_in": ("†", "not said in the video: a typical amount"),
                     "gesture": ("~", "estimated from her hand gesture"),
                     "on_screen": ("◦", "seen in the video, not said"),
                     "told_later": ("✓", "she told us later")},
           "footer": "Written from a home cooking video with Andaaz Se"},
    "hi": {"lang": "hi", "ingredients": "सामग्री", "method": "विधि", "tips": "सुझाव",
           "check": "उनसे पूछ लें", "look": "ध्यान दें:", "heat": "आँच",
           "levels": {"off": "बंद", "low": "धीमी", "medium": "मध्यम", "high": "तेज़"},
           "marks": {"filled_in": ("†", "वीडियो में नहीं बताया: आम तौर पर इतना"),
                     "gesture": ("~", "हाथ के इशारे से अंदाज़ा"),
                     "on_screen": ("◦", "वीडियो में दिखा, बोला नहीं"),
                     "told_later": ("✓", "बाद में बताया")},
           "footer": "घर के खाना बनाने के वीडियो से लिखी गई विधि · अंदाज़ से"},
}
HEAT_BARS = {"off": 0, "low": 1, "medium": 2, "high": 3}

CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; color: #2a2119; font-size: 10.5pt; line-height: 1.5; }
body.en { font-family: Georgia, "Times New Roman", "Liberation Serif", serif; }
body.hi { font-family: "Nirmala UI", "Noto Sans Devanagari", "Lohit Devanagari", "Mangal", sans-serif; font-size: 10.5pt; line-height: 1.65; }
h1 { font-size: 26pt; line-height: 1.15; margin: 0 0 3mm; color: #7c2d12; font-weight: 700; }
body.hi h1 { font-size: 24pt; }
.rule { height: 2px; background: #c2410c; width: 28mm; margin: 0 0 5mm; }
.photo { width: 100%; height: 68mm; object-fit: cover; border-radius: 3mm; display: block; margin-bottom: 6mm; }
.cols { display: grid; grid-template-columns: 34% 1fr; gap: 7mm; align-items: start; }
.ing { background: #fbf3e8; border-radius: 3mm; padding: 4.5mm 5mm; }
h2 { font-size: 13pt; margin: 0 0 2.5mm; color: #7c2d12; letter-spacing: .02em; }
body.en h2 { text-transform: uppercase; font-size: 11pt; letter-spacing: .08em; }
h3 { font-size: 10.5pt; margin: 3.5mm 0 1.5mm; color: #9a3412; }
h3:first-of-type { margin-top: 0; }
ul.ing-list { list-style: none; margin: 0; padding: 0; }
ul.ing-list li { padding: 1.2mm 0; border-bottom: 0.3mm solid #ead9c4; break-inside: avoid; }
ul.ing-list li:last-child { border-bottom: 0; }
.amt { display: block; color: #6b5a4b; font-size: 9.5pt; }
.mark { color: #b45309; font-weight: 700; margin-left: .6mm; }
ol.steps { list-style: none; margin: 0; padding: 0; }
ol.steps li { display: grid; grid-template-columns: 7mm 1fr; gap: 2mm; padding: 2mm 0; break-inside: avoid; }
.num { width: 6.5mm; height: 6.5mm; border-radius: 50%; background: #c2410c; color: #fff; font-weight: 700;
       font-size: 9pt; display: flex; align-items: center; justify-content: center; font-family: Georgia, serif; }
.look { display: block; color: #3f6212; font-size: 9.5pt; margin-top: .8mm; }
.heat { display: inline-flex; align-items: center; gap: 1.2mm; font-size: 8.5pt; color: #9a3412;
        border: 0.3mm solid #f1c9a5; border-radius: 10mm; padding: 0 2mm; margin-left: 1mm; white-space: nowrap;
        vertical-align: 1px; }
.bars { display: inline-flex; gap: .5mm; align-items: flex-end; }
.bars i { display: block; width: 1.1mm; background: #f1c9a5; border-radius: .3mm; }
.bars i:nth-child(1) { height: 1.6mm; } .bars i:nth-child(2) { height: 2.4mm; } .bars i:nth-child(3) { height: 3.2mm; }
.bars i.on { background: #c2410c; }
.box { margin-top: 5mm; padding: 4mm 5mm; border-radius: 3mm; break-inside: avoid; }
.tips { background: #f3f7ec; }
.check { background: #fff7ed; border: 0.3mm dashed #f1c9a5; }
.box ul { margin: 0; padding-left: 4.5mm; } .box li { margin: .8mm 0; }
.legend { margin-top: 5mm; font-size: 8.5pt; color: #7a6a5c; break-inside: avoid; }
.legend span { margin-right: 4mm; white-space: nowrap; }
.footer { margin-top: 3mm; font-size: 8pt; color: #a8998b; }
"""


def esc(x) -> str:
    return escape(str(x or ""))


def mark(source: str | None, L: dict) -> str:
    m = L["marks"].get(source or "")
    return f'<span class="mark" title="{esc(m[1])}">{m[0]}</span>' if m else ""


def heat_badge(level: str | None, L: dict) -> str:
    if not level:
        return ""
    on = HEAT_BARS.get(level, 0)
    bars = "".join(f'<i class="{"on" if n < on else ""}"></i>' for n in range(3))
    return f'<span class="heat"><span class="bars">{bars}</span>{esc(L["heat"])}: {esc(L["levels"].get(level, level))}</span>'


def page_html(recipe: dict, lang: str, photo: str | None = None) -> str:
    """One cookbook page in one language. Her Hindi words are not printed: they live on the results page."""
    L = LABELS[lang]
    title = recipe.get("title_hindi") if lang == "hi" and recipe.get("title_hindi") else recipe.get("title", "")
    ing, group = [], None
    from make_recipe import grouped
    for i in grouped(recipe.get("ingredients", [])):
        if i.get("group") and i.get("group") != group:
            group = i["group"]
            ing.append(f"</ul><h3>{esc(group)}</h3><ul class='ing-list'>")
        name = str(i.get("name") or "")
        name = name[:1].upper() + name[1:]  # "green peas" -> "Green peas"
        ing.append(f'<li>{esc(name)}{mark(i.get("source") if i.get("source") != "said" else None, L)}'
                   f'<span class="amt">{esc(i.get("amount"))}</span></li>')
    steps, stage, n = [], None, 0
    for s in recipe.get("steps", []):
        if s.get("stage") and s.get("stage") != stage:
            stage = s["stage"]
            steps.append(f"</ol><h3>{esc(stage)}</h3><ol class='steps'>")
        n += 1
        look = f'<span class="look">{esc(L["look"])} {esc(s["cue"])}</span>' if s.get("cue") else ""
        src = s.get("source") if s.get("source") in ("filled_in", "on_screen", "told_later") else None
        steps.append(f'<li><span class="num">{n}</span><div>{esc(s.get("instruction"))}{mark(src, L)}'
                     f'{heat_badge(s.get("heat"), L)}{look}</div></li>')
    used = {i.get("source") for i in recipe.get("ingredients", [])} | {s.get("source") for s in recipe.get("steps", [])}
    legend = "".join(f"<span><b>{sym}</b> {esc(text)}</span>" for key, (sym, text) in L["marks"].items() if key in used)
    tips = "".join(f"<li>{esc(t)}</li>" for t in recipe.get("tips", []))
    check = "".join(f"<li>{esc(q)}</li>" for q in recipe.get("unclear", []))
    img = f'<img class="photo" src="{esc(photo)}" alt="">' if photo else ""
    return (f'<!doctype html><html lang="{L["lang"]}"><head><meta charset="utf-8"><title>{esc(title)}</title>'
            f'<style>{CSS}</style></head><body class="{lang}"><h1>{esc(title)}</h1><div class="rule"></div>{img}'
            f'<div class="cols"><section class="ing"><h2>{esc(L["ingredients"])}</h2><ul class="ing-list">{"".join(ing)}'
            f'</ul></section><section><h2>{esc(L["method"])}</h2><ol class="steps">{"".join(steps)}</ol>'
            + (f'<div class="box tips"><h2>{esc(L["tips"])}</h2><ul>{tips}</ul></div>' if tips else "")
            + (f'<div class="box check"><h2>{esc(L["check"])}</h2><ul>{check}</ul></div>' if check else "")
            + (f'<div class="legend">{legend}</div>' if legend else "")
            + f'<div class="footer">{esc(L["footer"])}</div></section></div></body></html>')


def find_browser() -> str | None:
    """Chrome or Edge, to print the pages: both lay out Hindi text correctly."""
    for name in ("ANDAAZ_BROWSER",):
        if os.environ.get(name) and Path(os.environ[name]).exists():
            return os.environ[name]
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge", "microsoft-edge"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def print_pdf(html_path: Path, pdf_path: Path, browser: str, run=subprocess.run) -> Path:
    if pdf_path.exists():
        pdf_path.unlink()
    # In a container the browser runs as root, where Chrome's sandbox can't start.
    sandbox = ["--no-sandbox"] if os.environ.get("ANDAAZ_NO_SANDBOX") else []
    run([browser, "--headless=new", "--disable-gpu", *sandbox, "--no-pdf-header-footer", "--print-to-pdf-no-header",
         f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()],
        check=False, capture_output=True, timeout=180)
    if not pdf_path.exists():
        raise RuntimeError(f"the browser did not write {pdf_path}")
    return pdf_path


def pick_cover(out_dir: Path, video: str | None) -> Path | None:
    """A photo of the finished dish: the sharpest kept frame from the last 12% of the video, at full size if the
    video is there."""
    fpath = out_dir / "frames.json"
    if not fpath.exists():
        return None
    frames = json.loads(fpath.read_text(encoding="utf-8"))
    if not frames:
        return None
    end = max(f["t"] for f in frames)
    late = [f for f in frames if f["t"] >= end * 0.88] or frames[-3:]
    best = max(late, key=lambda f: f.get("sharpness", 0))
    cover = out_dir / "cover.jpg"
    if video and Path(video).exists():
        import cv2
        from watch_stove import frame_at
        frame = frame_at(video, best["t"])
        if frame is not None:
            cv2.imwrite(str(cover), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return cover
    src = out_dir / best["file"]
    if src.exists():
        shutil.copyfile(src, cover)
        return cover
    return None


def run(args: argparse.Namespace, printer=None) -> list[Path]:
    out_dir = Path(args.out_dir)
    if not (out_dir / "recipe.json").exists():
        raise SystemExit(f"No recipe yet in {out_dir}: run make_recipe.py first.")
    cover = pick_cover(out_dir, getattr(args, "video", None))
    browser = None if printer else find_browser()
    if printer is None and browser is None:
        raise SystemExit("Chrome or Edge is needed to print the cookbook PDFs (or set ANDAAZ_BROWSER).")
    printer = printer or (lambda html, pdf: print_pdf(html, pdf, browser))
    made = []
    for lang, name in (("en", "recipe.json"), ("hi", "recipe_hi.json")):
        path = out_dir / name
        if not path.exists():
            print(f"No {name}, so no {lang} cookbook page (make_recipe.py writes it).")
            continue
        recipe = json.loads(path.read_text(encoding="utf-8"))
        html = out_dir / f"cookbook_{lang}.html"
        html.write_text(page_html(recipe, lang, cover.name if cover else None), encoding="utf-8")
        made.append(printer(html, out_dir / f"cookbook_{lang}.pdf"))
        print(f"Cookbook ({lang}): {made[-1]}")
    return made


def main(argv=None) -> None:
    from make_page import utf8_output
    utf8_output()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", help="the clip's output folder, e.g. out/recipe1")
    p.add_argument("--video", default=None, help="the clip, for a full-size photo of the finished dish")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
