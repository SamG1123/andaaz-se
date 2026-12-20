#!/usr/bin/env python3
"""A results page for one clip, to open in any browser. No server, no AWS.

Reads what the other steps wrote in the clip's folder and shows whatever is there:
  recipe.json   the beginner recipe, every line labelled with where it came from
  aligned.json  each vague amount ("थोड़ा सा") with what she said or what her hands showed, and a still
  visual.json   the heat over time, read from the flame or the knob
  notes.json    open questions for her, and her answers
  words.json    her words, with times
With the video next to it, every time on the page is a link that plays the video from there.

Output: index.html in the clip's folder.

Example:
  python scripts/make_page.py out/recipe1 --video data/recipe1_steady.mp4
"""
from __future__ import annotations

import argparse
import json
import os
from html import escape
from pathlib import Path

from watch_stove import heat_periods

SOURCE_TAGS = {
    "said": ("her words", "said"), "her_words": ("her words", "said"),
    "gesture": ("from her hands", "hand"), "on_screen": ("seen on video", "video"),
    "told_later": ("she told us later", "later"), "filled_in": ("filled in, not from her", "filled"),
    "unknown": ("not known", "unknown"),
}
WEAK_FRAMES, WEAK_AGREEMENT = 5, 0.6  # a hand reading below these is shown as weak

CSS = """
:root{--ink:#2b2118;--muted:#7a6a5c;--paper:#fffaf3;--card:#fff;--line:#eadfce;--saffron:#c2410c;--leaf:#3f7d3a;
 --sky:#2f6690;--plum:#6d28d9;--chilli:#b91c1c}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 20px 60px}
header h1{font-size:2rem;margin:0;letter-spacing:-.01em} header .hi{color:var(--saffron);font-weight:600}
header p{color:var(--muted);margin:.3rem 0 0}
.legend{display:flex;flex-wrap:wrap;gap:6px;margin:16px 0 4px}
.tag{display:inline-block;font-size:.75rem;font-weight:600;padding:1px 8px;border-radius:999px;border:1px solid;white-space:nowrap}
.tag.said{color:var(--ink);border-color:#cbb9a4;background:#f6efe5}.tag.hand{color:var(--saffron);border-color:#f3c3a6;background:#fff1e8}
.tag.video{color:var(--sky);border-color:#b8d0e3;background:#eef5fb}.tag.later{color:var(--leaf);border-color:#bfdcbb;background:#eff8ee}
.tag.filled{color:var(--plum);border-color:#d7c6f7;background:#f5f0ff}.tag.unknown{color:var(--muted);border-color:var(--line)}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:20px;align-items:start}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-top:20px}
h2{font-size:1.1rem;margin:0 0 10px} h2 small{color:var(--muted);font-weight:400}
ul.ing{list-style:none;padding:0;margin:0} ul.ing li{padding:8px 0;border-top:1px solid var(--line)} ul.ing li:first-child{border:0}
.amt{color:var(--muted)} .note{display:block;font-size:.85rem;color:var(--plum)}
ol.steps{padding-left:1.3rem;margin:0} ol.steps li{padding:10px 0 10px 4px;border-top:1px solid var(--line)} ol.steps li:first-child{border:0}
.her{display:block;font-style:italic;color:#5b4a3c;margin-top:2px} .cue{display:block;color:var(--leaf)} .heat{display:block;color:var(--chilli)}
a.t{color:var(--sky);font-size:.8rem;text-decoration:none;border-bottom:1px dotted;margin-left:4px;cursor:pointer}
video{width:100%;border-radius:10px;background:#000;max-height:360px}
.hands{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}
.hands figure{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fdfaf6}
.hands img,.hands .noimg{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}
.hands .noimg{display:flex;align-items:center;justify-content:center;background:#f3ece2;color:var(--muted);font-size:.85rem}
.weak{font-size:.8rem;color:var(--muted)}
.hands figcaption{padding:8px 10px;font-size:.9rem} .hands b{font-size:1rem}
.bar{display:flex;height:30px;border-radius:8px;overflow:hidden;border:1px solid var(--line);margin:6px 0 4px}
.bar div{display:flex;align-items:center;justify-content:center;font-size:.75rem;font-weight:600;color:#fff;overflow:hidden;white-space:nowrap}
.h-none{background:#efe7dc;color:var(--muted)!important}.h-off{background:#9ca3af}.h-low{background:#f59e0b}
.h-medium{background:#ea580c}.h-high{background:#b91c1c}
.axis{display:flex;justify-content:space-between;font-size:.75rem;color:var(--muted)}
.muted{color:var(--muted)} .empty{color:var(--muted);font-style:italic}
details summary{cursor:pointer;font-weight:600} .words p{margin:.35rem 0}
ul.ask{margin:0;padding-left:1.2rem} ul.ask li{margin:.3rem 0} .ans{color:var(--leaf)}
"""

SCRIPT = """
document.addEventListener('click', e => {
  const a = e.target.closest('a.t'); if (!a) return;
  const v = document.getElementById('v'); if (!v) return;
  e.preventDefault(); v.currentTime = parseFloat(a.dataset.t); v.play(); v.scrollIntoView({behavior: 'smooth', block: 'center'});
});
"""


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def mmss(x: float | None) -> str:
    return "" if x is None else f"{int(x // 60)}:{int(x % 60):02d}"


def jump(t: float | None, has_video: bool) -> str:
    if t is None:
        return ""
    if not has_video:
        return f' <span class="muted">({mmss(t)})</span>'
    return f'<a class="t" data-t="{float(t):.1f}" href="#">▶ {mmss(t)}</a>'


def tag(source: str | None) -> str:
    if not source or source not in SOURCE_TAGS:
        return ""
    label, cls = SOURCE_TAGS[source]
    return f'<span class="tag {cls}">{escape(label)}</span>'


def recipe_html(r: dict, has_video: bool) -> str:
    ing = []
    for i in r.get("ingredients", []):
        note = f'<span class="note">{escape(i["filled_note"])}</span>' if i.get("filled_note") else ""
        ing.append(f'<li><b>{escape(i.get("name", ""))}</b> <span class="amt">{escape(i.get("amount", ""))}</span> '
                   f'{tag(i.get("source"))}{jump(i.get("at_seconds"), has_video)}{note}</li>')
    steps = []
    for s in r.get("steps", []):
        parts = [escape(s.get("instruction", "")), " ", tag(s.get("source")) if s.get("source") != "her_words" else "",
                 jump(s.get("at_seconds"), has_video)]
        if s.get("her_words"):
            parts.append(f'<span class="her">“{escape(s["her_words"])}”</span>')
        if s.get("heat"):
            where = SOURCE_TAGS.get(s.get("heat_source") or "", ("", ""))[0]
            parts.append(f'<span class="heat">Flame: {escape(s["heat"])}{" · " + escape(where) if where else ""}</span>')
        if s.get("cue"):
            parts.append(f'<span class="cue">Watch for: {escape(s["cue"])}</span>')
        if s.get("filled_note"):
            parts.append(f'<span class="note">Filled in: {escape(s["filled_note"])}</span>')
        steps.append(f"<li>{''.join(parts)}</li>")
    tips = "".join(f"<li>{escape(t)}</li>" for t in r.get("tips", []))
    return (f'<div class="grid"><section><h2>Ingredients</h2><ul class="ing">{"".join(ing)}</ul></section>'
            f'<section><h2>Steps</h2><ol class="steps">{"".join(steps)}</ol>'
            + (f'<h2 style="margin-top:16px">Tips</h2><ul>{tips}</ul>' if tips else "") + "</section></div>")


def hands_html(aligned: dict, has_video: bool) -> str:
    items = [(c.get("start"), c.get("phrase", ""), c) for c in aligned.get("cues", [])]
    items += [(a.get("t"), f"(not said) {a.get('looks_like', '')}", a) for a in aligned.get("adds", [])]
    figs = []
    for t, phrase, c in sorted(items, key=lambda x: x[0] or 0):
        if c.get("said_amount"):
            how = f'{tag("said")} she names it: <b>{escape(c["said_amount"])}</b>'
        elif c.get("gesture") not in (None, "unknown"):
            weak = (c.get("frames_seen") or 0) < WEAK_FRAMES or (c.get("agreement") or 0) < WEAK_AGREEMENT
            how = (f'{tag("gesture")} looked like {escape(c.get("gesture", "").replace("_", " "))}: '
                   f'{escape(c.get("amount_guess", ""))}?'
                   + (f'<br><span class="weak">weak reading ({c.get("frames_seen")} frames, '
                      f'{int(round((c.get("agreement") or 0) * 100))}% agree)</span>' if weak else ""))
        else:
            how = '<span class="muted">her hands were not clear</span>'
        img = (f'<img src="{escape(c["still"])}" alt="{escape(phrase)}" loading="lazy">' if c.get("still")
               else '<div class="noimg">her hands are out of view</div>')
        figs.append(f'<figure>{img}<figcaption><b>“{escape(phrase.strip(" ,।"))}”</b>{jump(t, has_video)}<br>{how}'
                    f'</figcaption></figure>')
    if not figs:
        return ""
    return (f'<section><h2>Her “itna sa” <small>· each vague amount, and what she said or showed</small></h2>'
            f'<div class="hands">{"".join(figs)}</div></section>')


def heat_html(visual: dict | None, duration: float | None, has_video: bool) -> str:
    if not visual:
        return ""
    periods = heat_periods(visual.get("notes", []))
    if not periods:
        return ""
    end = max(duration or 0, periods[-1]["end"]) or 1
    segs, t = [], 0.0
    for p in periods:
        if p["start"] > t:
            segs.append(("none", t, p["start"]))
        segs.append((p["heat"], p["start"], p["end"]))
        t = p["end"]
    if t < end:
        segs.append(("none", t, end))
    bar = "".join(f'<div class="h-{h}" style="flex:{max(b - a, 0.01):.1f}" title="{h if h != "none" else "not known"} '
                  f'{mmss(a)}–{mmss(b)}">{h if h != "none" and (b - a) / end > 0.06 else ""}</div>' for h, a, b in segs)
    rows = "".join(f'<li><b>{escape(p["heat"])}</b> from {jump(p["start"], has_video) or mmss(p["start"])} '
                   f'to {mmss(p["end"])} <span class="muted">· read from the {escape(p["from"])}</span></li>'
                   for p in periods)
    who = "an image model" if visual.get("source") in ("bedrock", "ollama", "gemini") else "the person who filmed it"
    draft = ' <span class="tag filled">draft: check before use</span>' if "DRAFT" in str(visual.get("how", "")) else ""
    return (f'<section><h2>Heat <small>· she rarely says it; noted by {who} from the video</small>{draft}</h2>'
            f'<div class="bar">{bar}</div><div class="axis"><span>0:00</span><span>{mmss(end)}</span></div>'
            f'<ul>{rows}</ul></section>')


def ask_html(recipe: dict | None, notes: dict | None) -> str:
    answers = {str(a.get("about", "")).strip(): str(a.get("answer") or "").strip() for a in (notes or {}).get("answers", [])}
    questions = list(dict.fromkeys([*(recipe or {}).get("unclear", []), *answers]))
    if not questions:
        return ""
    items = "".join(f'<li>{escape(q)}' + (f' <span class="ans">→ {escape(answers[q])}</span>' if answers.get(q) else "")
                    + "</li>" for q in questions)
    return (f'<section><h2>Ask her about <small>· write her answers in notes.json and run the recipe step '
            f'again</small></h2><ul class="ask">{items}</ul></section>')


def words_html(words: list[dict] | None, has_video: bool) -> str:
    if not words:
        return ""
    lines, cur, start, prev = [], [], None, None
    for w in words:
        if cur and (w["start"] - prev > 1.5 or w["end"] - start > 12):
            lines.append((start, " ".join(cur)))
            cur, start = [], None
        start = w["start"] if start is None else start
        cur.append(w["word"])
        prev = w["end"]
    if cur:
        lines.append((start, " ".join(cur)))
    body = "".join(f"<p>{jump(t, has_video)} {escape(text)}</p>" for t, text in lines)
    return (f'<section><details><summary>Her words, as spoken ({len(words)} words)</summary>'
            f'<div class="words">{body}</div></details></section>')


def build(out_dir: Path, video: str | None = None) -> str:
    recipe = load(out_dir / "recipe.json")
    aligned = load(out_dir / "aligned.json") or {}
    visual = load(out_dir / "visual.json")
    notes = load(out_dir / "notes.json")
    words = load(out_dir / "words.json")
    summary = load(out_dir / "hands_summary.json") or {}
    has_video = bool(video)
    duration = summary.get("duration_s") or (words[-1]["end"] if words else None)

    if recipe:
        title = escape(recipe.get("title", out_dir.name))
        hi = f' <span class="hi">{escape(recipe["title_hindi"])}</span>' if recipe.get("title_hindi") else ""
        sub = "A beginner recipe from her video. Every line says where it came from."
        main = recipe_html(recipe, has_video)
    else:
        title, hi = escape(out_dir.name), ""
        sub = "What the video shows so far. The recipe is written in the last step (make_recipe.py)."
        main = ('<section><h2>Recipe</h2><p class="empty">Not written yet: run the recipe step with a model '
                '(Amazon Bedrock, or a local model through Ollama).</p></section>')
    legend = "".join(tag(k) for k in ("said", "gesture", "on_screen", "told_later", "filled_in"))
    pdfs = [(f"cookbook_{l}.pdf", name) for l, name in (("en", "Cookbook (English, PDF)"), ("hi", "कुकबुक (हिंदी, PDF)"))
            if (out_dir / f"cookbook_{l}.pdf").exists()]
    if pdfs:
        sub += " " + " · ".join(f'<a href="{p}" target="_blank">{escape(n)}</a>' for p, n in pdfs)
    player = ""
    if video:
        rel = os.path.relpath(video, out_dir).replace(os.sep, "/")
        player = f'<section><video id="v" src="{escape(rel)}#t=1" controls preload="metadata"></video></section>'
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title} · Andaaz Se</title>'
            f'<style>{CSS}</style></head><body><main><header><h1>{title}{hi}</h1><p>{sub}</p>'
            f'<div class="legend">{legend}</div></header>{player}{main}{hands_html(aligned, has_video)}'
            f'{heat_html(visual, duration, has_video)}{ask_html(recipe, notes)}{words_html(words, has_video)}'
            f'<p class="muted" style="margin-top:24px">Made with Andaaz Se</p></main><script>{SCRIPT}</script></body></html>')


def run(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    page = out_dir / "index.html"
    page.write_text(build(out_dir, getattr(args, "video", None)), encoding="utf-8")
    print(f"Results page: {page.resolve()}")
    return page


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> None:
    utf8_output()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", help="the clip's output folder, e.g. out/recipe1")
    p.add_argument("--video", default=None, help="the clip, so times on the page play the video from there")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
