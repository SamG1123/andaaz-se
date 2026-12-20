#!/usr/bin/env python3
"""Day 3: a Strands agent on Amazon Bedrock turns aligned.json into a beginner recipe.

Inputs in the clip's folder: aligned.json (her words, hand gestures, and things she added
without naming them), and if present visual.json (heat and pan, from watch_stove.py) and
notes.json (her answers to the "Ask her about" questions). Optional --reference: a text file
with a published recipe for the same dish, used only to fill gaps.

Every step and amount says where it came from:
  her_words / said  she said it            gesture    her hands showed it
  on_screen         the camera showed it   told_later she answered it afterwards (notes.json)
  filled_in         she didn't say it; filled from the reference or standard home-cooking
                    practice, with the reason

Output: recipe.json (structured) and recipe.md (readable) in the same folder. notes.json is
created with each open question and an empty answer: ask her, fill the answers, run again.

Example:
  python scripts/make_recipe.py out/test_clip --region us-east-1
  python scripts/make_recipe.py out/my_recording --region us-east-1 --reference data/reference_recipe.txt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, Field

from gestures import AMOUNTS, amount_for
from watch_stove import heat_periods

DEFAULT_MODEL = "amazon.nova-lite-v1:0"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"  # cloud fallback while AWS is unavailable; key in GEMINI_API_KEY
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"  # local fallback; needs tool calling. 7b is better but too slow on a laptop CPU
OLLAMA_CONTEXT = 20480  # tokens: system prompt + her words + the schema + the recipe it writes
# Ollama spreads work over every core; on laptop chips with fast and slow cores that made writing 3-4x slower
# than 8 threads (i5-1340P: 3 vs 11 tokens/s). Override with ANDAAZ_OLLAMA_THREADS.
OLLAMA_THREADS = int(os.environ.get("ANDAAZ_OLLAMA_THREADS") or min(8, os.cpu_count() or 8))
OLLAMA_MAX_OUTPUT = 7000  # tokens; a recipe with Hindi quotes runs 3,000-5,000. Stops a small model looping forever

SYSTEM_PROMPT = """You turn an elder's spoken Hindi cooking video into a recipe a nervous beginner can follow.
You get her words with timestamps, notes on what her hands showed when she used vague amounts,
and sometimes notes on what the camera showed (flame level, what is in the pan) and a reference recipe.
Rules:
- Write the recipe in simple English. In her_words, quote her own Hindi words for the step, copied exactly
  but short: the key phrase, at most about 12 words (the page links each step to that moment in the video).
  Leave her_words empty for a step she never spoke.
- Keep her sensory cues (colour, smell, sound, texture: "jab tak ghee alag na ho jaye") as their own field. They matter more than times.
- For a vague amount with a hand gesture, call amount_for_gesture and use its answer, marked "about".
  If she names the amount herself, use her words. Her hands are often holding a spoon or jar, so a gesture seen
  with few frames or low agreement is weak evidence. Not every "थोड़ा" is an amount ("थोड़ा फ्राई करें" means fry
  a little): read her sentence.
- Check every hand reading against the ingredient. If it makes no sense for it (tablespoons of hing or haldi,
  "both hands" of a spice, a pinch of oil to grease the dough), do not use it: fill the amount from the reference
  recipe as "filled_in", and ask her.
- Heat: the video notes give heat settings as time ranges, read from the flame, the knob or a display.
  Give each step the setting in force at its time, with heat_source "on_screen". Before the first reading
  the heat is not known. Give heat only to steps cooked on the stove: leave it empty for grinding, kneading,
  resting, shaping or filling, even if the stove is on at that time.
- Things she added without naming: list each as an ingredient with source "on_screen". Name it by how it
  looked, with your best guess after it, e.g. "yellow powder (looks like turmeric)"; the reference recipe can
  help you guess. Never state the guess as fact. Amount: if her hand showed a gesture, call amount_for_gesture;
  otherwise use how she added it ("one spoon"), or "not known". Put it in the step at that time, and add a
  question to unclear naming the time, e.g. "At 2:15 she added a white powder: salt or sugar? How much?"
- Her later answers (notes.json): use them with source "told_later" (heat_source "told_later" for heat).
  They replace your guesses and fills for the same thing. Do not ask again what she already answered.
- Gaps: when a beginner could not go on without a missing detail (an amount, a time, a heat level, a step she
  skipped), fill it from the reference recipe if one is given, otherwise from standard home practice for this dish.
  Mark it source "filled_in" and say in filled_note what you added and where from. Keep fills small and few.
  Every filled-in amount is a guess about her cooking: also add a question to unclear so it can be checked
  with her, e.g. "How much water for the dough? (filled in: about 1/2 cup)".
- In unclear, write times as m:ss (2:52), never in seconds.
- Never present a filled-in detail as hers. Never invent what she did; if you can't fill it sensibly, add it to unclear.
- Keep the order she cooks in.
- It is a recipe and nothing else: no story, no introduction, no memories, no praise, no talk about her or
  the family. Each instruction is one plain cooking action. Tips are short practical cooking tips only.
- Give the recipe only by calling the Recipe tool, once. Do not write it out as text first."""


class Ingredient(BaseModel):
    name: str = Field(description="ingredient in English, Hindi name in brackets if she said it")
    amount: str = Field(description="amount as she said it, or the gesture-based estimate starting with 'about'")
    source: Literal["said", "gesture", "on_screen", "told_later", "filled_in", "unknown"] = Field(
        description="'said' if she said it, 'gesture' if from her hands, 'on_screen' if only seen on video, "
                    "'told_later' if from her later answers, 'filled_in' if you filled it, 'unknown'")
    filled_note: str | None = Field(default=None, description="for filled_in: what you added and where from")
    at_seconds: float | None = Field(default=None, description="when in the video she mentions it")


class Step(BaseModel):
    instruction: str = Field(description="one clear action for a beginner")
    her_words: str = Field(description="a short quote of her exact Hindi words for this step (at most ~12 words)")
    cue: str | None = Field(default=None, description="what to look, smell or listen for before moving on")
    heat: Literal["off", "low", "medium", "high"] | None = Field(default=None, description="flame level for this step")
    heat_source: Literal["said", "on_screen", "told_later", "filled_in"] | None = None
    source: Literal["her_words", "on_screen", "told_later", "filled_in"] = Field(
        default="her_words", description="where the step itself comes from")
    filled_note: str | None = Field(default=None, description="for anything filled_in: what and where from")
    at_seconds: float | None = None


class Recipe(BaseModel):
    title: str
    title_hindi: str | None = None
    ingredients: list[Ingredient]
    steps: list[Step]
    tips: list[str] = Field(default_factory=list, description="short practical cooking tips only; no story")
    unclear: list[str] = Field(default_factory=list, description="things a beginner should ask her about")


def amount_for_gesture(gesture: str, ingredient: str = "") -> str:
    """Turn a hand gesture seen in the video into a rough kitchen amount.

    Args:
        gesture: one of pinch, small_gap, cupped_palm, fist, two_hands, open_palm, unknown
        ingredient: what she was adding, for context
    """
    a = amount_for(gesture)
    note = f" of {ingredient}" if ingredient else ""
    return f"{a['amount']}{note} (from her hand: {gesture}{', ' + a['hindi'] if a['hindi'] else ''})"


def mmss(x: float) -> str:
    return f"{int(x // 60)}:{int(x % 60):02d}"


def visual_lines(visual: dict | None) -> list[str]:
    if not visual:
        return []
    notes = visual.get("notes", [])
    periods = heat_periods(notes)
    pans = [n for n in notes if n.get("pan")]
    if not periods and not pans:
        return []
    who = "an image model" if visual.get("source") in ("bedrock", "ollama") else "the person who filmed it"
    out = ["", f"What the camera shows (noted by {who}; she did not say these):"]
    if periods:
        out.append("Heat settings (each holds until the next):")
        for p in periods:
            src = {"knob": "read from the knob", "flame": "seen in the flame",
                   "display": "read from the display"}.get(p["from"], "seen on video")
            out.append(f"  from {p['start']:.1f}s to {p['end']:.1f}s: {p['heat']} ({src}, {p['readings']} reading{'s' if p['readings'] != 1 else ''})")
        if visual.get("knob"):
            out.append(f"  (knob described by the person who filmed it as: {visual['knob']})")
    if pans:
        out.append("The pan:")
        out += [f"  [{float(n['t']):.1f}s] {n['pan']}" for n in pans]
    return out


def add_lines(aligned: dict) -> list[str]:
    adds = aligned.get("adds") or []
    if not adds:
        return []
    out = ["", "Things she added without naming them (seen on video):"]
    for a in adds:
        how = f", {a['how']}" if a.get("how") else ""
        hand = (f"; her hand shows: {a['gesture']} (seen in {a['frames_seen']} frames)"
                if a.get("gesture") not in (None, "unknown") else "; her hand shape was not clear")
        said = f'; her words around then: "{a["words_nearby"]}"' if a.get("words_nearby") else ""
        out.append(f"[{a['t']:.1f}s, {mmss(a['t'])}] looks like {a['looks_like']}{how}{hand}{said}")
    return out


def answered(notes: dict | None) -> list[dict]:
    return [a for a in (notes or {}).get("answers", []) if str(a.get("answer") or "").strip()]


def notes_lines(notes: dict | None) -> list[str]:
    got = answered(notes)
    if not got:
        return []
    out = ["", "Her answers when asked later (use as source told_later):"]
    out += [f"- Q: {a.get('about', '')}  A: {a['answer']}" for a in got]
    return out


def build_prompt(aligned: dict, visual: dict | None = None, reference: str | None = None,
                 notes: dict | None = None) -> str:
    lines = ["Her words, in order (seconds from the start):"]
    for s in aligned["segments"]:
        lines.append(f"[{s['start']:.1f}s] {s['text']}")
        for n in s.get("cues", []):
            c = aligned["cues"][n]
            seen = f"; the camera sees her add: {c['seen_adding']}" if c.get("seen_adding") else ""
            if c.get("said_amount"):
                lines.append(f"    -> at {c['start']:.1f}s she says '{c['phrase']}' and names the amount herself: "
                             f"'{c['said_amount']}' (use her words, source said){seen}")
            else:
                lines.append(f"    -> at {c['start']:.1f}s she says '{c['phrase']}' and her hand shows: {c['gesture']} "
                             f"(seen in {c['frames_seen']} frames, agreement {c['agreement']}){seen}")
    lines += add_lines(aligned)
    lines += visual_lines(visual)
    lines += notes_lines(notes)
    if reference:
        lines += ["", "Reference recipe for the same dish (use only to fill gaps, never instead of her words):",
                  reference.strip()[:6000]]
    lines.append("")
    lines.append("Gestures you may see: " + ", ".join(AMOUNTS))
    lines.append("Write the beginner recipe.")
    return "\n".join(lines)


def make_agent(model_id: str, region: str | None, temperature: float,
               provider: str = "bedrock", ollama_host: str = "http://localhost:11434"):
    """Build the Strands agent. provider="ollama" runs the same agent on a local model
    (fallback while AWS is unavailable); the default is Amazon Bedrock."""
    from strands import Agent, tool

    if provider == "gemini":
        from strands.models.gemini import GeminiModel
        model = GeminiModel(model_id=model_id, params={"temperature": temperature})  # key from GEMINI_API_KEY
    elif provider == "ollama":
        from strands.models.ollama import OllamaModel
        # Ollama's default context is 4096 tokens and it silently drops the start of a longer prompt
        # (the rules). Her Hindi words are token-heavy, so give the whole prompt and the recipe room.
        model = OllamaModel(host=ollama_host, model_id=model_id, temperature=temperature,
                            options={"num_ctx": OLLAMA_CONTEXT, "num_thread": OLLAMA_THREADS}, max_tokens=OLLAMA_MAX_OUTPUT, keep_alive="15m")
    else:
        from strands.models import BedrockModel
        model = BedrockModel(model_id=model_id, region_name=region, temperature=temperature)
    return Agent(model=model, system_prompt=SYSTEM_PROMPT, tools=[tool(amount_for_gesture)],
                 callback_handler=None)


def to_markdown(r: Recipe) -> str:
    def ts(x):
        return f" _({int(x // 60)}:{int(x % 60):02d})_" if x is not None else ""
    out = [f"# {r.title}" + (f" ({r.title_hindi})" if r.title_hindi else ""), "", "## Ingredients", ""]
    for i in r.ingredients:
        mark = {"gesture": " (from her hands)", "on_screen": " (seen on video, not said)",
                "told_later": " (she told us later)", "filled_in": " (filled in, not from her)"}.get(i.source, "")
        note = f": {i.filled_note}" if i.source == "filled_in" and i.filled_note else ""
        out.append(f"- **{i.name}**: {i.amount}{mark}{note}{ts(i.at_seconds)}")
    out += ["", "## Steps", ""]
    for n, s in enumerate(r.steps, 1):
        tag = {"on_screen": " _(seen on video)_", "told_later": " _(she told us later)_",
               "filled_in": " _(filled in, not from her)_"}.get(s.source, "")
        out.append(f"{n}. {s.instruction}{tag}{ts(s.at_seconds)}")
        if s.her_words:
            out.append(f"    - She says: \"{s.her_words}\"")
        if s.heat:
            where = {"on_screen": "seen on video", "filled_in": "filled in", "said": "she said",
                     "told_later": "she told us later"}.get(s.heat_source or "", "")
            out.append(f"    - Flame: {s.heat}" + (f" ({where})" if where else ""))
        if s.cue:
            out.append(f"    - Watch for: {s.cue}")
        if s.filled_note:
            out.append(f"    - Filled in: {s.filled_note}")
    if r.tips:
        out += ["", "## Tips", ""] + [f"- {t}" for t in r.tips]
    if r.unclear:
        out += ["", "## Ask her about", ""] + [f"- {u}" for u in r.unclear]
    return "\n".join(out) + "\n"


def update_notes(path: Path, unclear: list[str]) -> int:
    """Add each new open question to notes.json with an empty answer; keep everything already there."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "how": "Ask her these, write her answer (in any language) in 'answer', and run make_recipe.py again. "
               "Leave an answer empty if she isn't sure.",
        "answers": []}
    have = {str(a.get("about", "")).strip() for a in data.get("answers", [])}
    new = [q for q in unclear if q.strip() and q.strip() not in have]
    data.setdefault("answers", []).extend({"about": q, "answer": ""} for q in new)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(new)


def run(args: argparse.Namespace, agent=None) -> Path:
    out_dir = Path(args.out_dir)
    aligned = json.loads((out_dir / "aligned.json").read_text(encoding="utf-8"))
    vpath = out_dir / "visual.json"
    visual = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else None
    ref = getattr(args, "reference", None)
    reference = Path(ref).read_text(encoding="utf-8") if ref else None
    npath = out_dir / "notes.json"
    notes = json.loads(npath.read_text(encoding="utf-8")) if npath.exists() else None
    prompt = build_prompt(aligned, visual, reference, notes)
    (out_dir / "recipe_prompt.txt").write_text(prompt, encoding="utf-8")
    provider = getattr(args, "provider", "bedrock")
    model_id = args.model
    if provider == "gemini" and model_id == DEFAULT_MODEL:
        model_id = DEFAULT_GEMINI_MODEL
    if provider == "ollama" and model_id == DEFAULT_MODEL:
        model_id = DEFAULT_OLLAMA_MODEL
    agent = agent or make_agent(model_id, args.region, args.temperature, provider,
                                getattr(args, "ollama_host", "http://localhost:11434"))
    try:
        result = agent(prompt, structured_output_model=Recipe)
    except Exception as e:
        if type(e).__name__ == "MaxTokensReachedException":
            raise SystemExit("The model ran out of room before finishing the recipe (its output cap). "
                             "Try again, or use a bigger model / Bedrock.") from e
        raise
    recipe: Recipe = result.structured_output
    (out_dir / "recipe.json").write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "recipe.md").write_text(to_markdown(recipe), encoding="utf-8")
    print(f"Recipe: {recipe.title} - {len(recipe.ingredients)} ingredients, {len(recipe.steps)} steps -> {out_dir / 'recipe.md'}")
    if update_notes(npath, recipe.unclear):
        print(f"Open questions for her are in {npath}: fill in her answers and run again.")
    return out_dir


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from .env (git-ignored) into the environment, so API keys stay out of commands.
    A variable already set in the environment wins."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.removeprefix("export ").strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv=None) -> None:
    utf8_output()
    load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", help="folder with aligned.json")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Bedrock model id (default {DEFAULT_MODEL})")
    p.add_argument("--region", default=None, help="AWS region (default: your AWS config)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--provider", choices=["bedrock", "gemini", "ollama"], default="bedrock",
                   help="bedrock (default); gemini (Google, key in GEMINI_API_KEY) or ollama (local) run the same "
                        "Strands agent if AWS is unavailable")
    p.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama server address (with --provider ollama)")
    p.add_argument("--reference", default=None, help="text file with a published recipe for the same dish, to fill gaps")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
