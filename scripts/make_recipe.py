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
import re
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, Field

from gestures import AMOUNTS, amount_for
from watch_stove import heat_periods

# Nova 2 Lite through its US inference profile; Nova Lite (v1) garbled the long structured recipe.
# Kimi K2.5 wrote the most careful recipe of the Bedrock models tried (honest sources, sensible fills, Hindi version);
# Nova Lite/Pro broke the long answer, Nova 2 Lite mislabelled sources. ANDAAZ_BEDROCK_MODEL picks another.
DEFAULT_MODEL = os.environ.get("ANDAAZ_BEDROCK_MODEL") or "moonshotai.kimi-k2.5"
BEDROCK_MAX_OUTPUT = 16000  # tokens; a recipe with its Hindi words runs to ~8-10k
BEDROCK_MODELS = [DEFAULT_MODEL, "moonshotai.kimi-k2.5", "openai.gpt-oss-120b-1:0", "us.amazon.nova-2-lite-v1:0"]
# Cloud fallback while AWS is unavailable (key in GEMINI_API_KEY). Lite answers in seconds on the free tier;
# when a model is overloaded or out of quota the next one is tried.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-3.5-flash"]
DEFAULT_GEMINI_MODEL = GEMINI_MODELS[0]


def is_busy(e: Exception) -> bool:
    """Overloaded or out of quota: worth trying another model, not a mistake in the request."""
    text = f"{type(e).__name__} {e}"
    return any(k in text for k in ("Throttled", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "high demand", "429", "503",
                                   # the model broke its own answer (Bedrock): another model may not
                                   "modelStreamErrorException", "invalid sequence",
                                   # the account can't use this model (yet): try the next one
                                   "not available for this account", "use case details have not been submitted"))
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
- Write the recipe in simple English, and only English: no Hindi or Devanagari in any field except her_words and
  title_hindi (a separate Hindi version is made from yours). Name ingredients in English ("Asafoetida (hing)" is
  fine in Latin letters) and give amounts in English ("1 bowl", "half a spoon", "a pinch").
- Group ingredients by what they are for when the dish has parts (group "For the filling", "For the dough",
  "For frying"), and give each step a short stage name ("Make the filling", "Make the dough", "Shape and fry").
  Leave both empty for a simple dish. In her_words, quote her own Hindi words for the step, copied exactly
  but short: the key phrase, at most about 12 words (the page links each step to that moment in the video).
  Leave her_words empty for a step she never spoke.
- Keep her sensory cues (colour, smell, sound, texture: "jab tak ghee alag na ho jaye") as their own field. They matter more than times.
  Leave cue empty when there is no real sign to look for; never just restate the step ("oil heated").
- Keep her units: कटोरी is a bowl, चम्मच a spoon, चुटकी a pinch. Never turn them into cups, tsp or tbsp.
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
- Things she added without naming: these are moments the camera saw something go in. First match each to what
  she named: a sighting within about 30 seconds of an ingredient she named, and that fits it (yellow powder
  near turmeric, green leaves near coriander), IS that ingredient: do not list it again. Sightings that fit
  nothing in this dish (an egg in a vegetarian snack) are likely misreads: put them in unclear as a question,
  not in the ingredients. List each remaining one as an ingredient with source "on_screen". Name it by how it
  looked, with your best guess after it, e.g. "yellow powder (looks like turmeric)"; the reference recipe can
  help you guess. Never state the guess as fact. Water and oil are measured in spoons, bowls or glasses, never
  pinches. Amount: if her hand showed a gesture, call amount_for_gesture;
  otherwise use how she added it ("one spoon"), or "not known". Put it in the step at that time, and add a
  question to unclear naming the time, e.g. "At 2:15 she added a white powder: salt or sugar? How much?"
- Hindi kitchen words: ajwain = carom seeds, hing = asafoetida, jeera = cumin, saunf = fennel, haldi = turmeric,
  dhaniya = coriander, methi = fenugreek, atta = whole-wheat flour, maida = all-purpose flour, besan = gram flour,
  moyan = oil rubbed into the flour.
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
    name: str = Field(description="ingredient in English only (Latin letters)")
    group: str = Field(default="", description="what it is for, e.g. 'For the filling'; empty for a simple dish")
    amount: str = Field(description="amount as she said it, or the gesture-based estimate starting with 'about'")
    source: Literal["said", "gesture", "on_screen", "told_later", "filled_in", "unknown"] = Field(
        description="'said' if she said it, 'gesture' if from her hands, 'on_screen' if only seen on video, "
                    "'told_later' if from her later answers, 'filled_in' if you filled it, 'unknown'")
    filled_note: str | None = Field(default=None, description="for filled_in: what you added and where from")
    at_seconds: float | None = Field(default=None, description="when in the video she mentions it")


class Step(BaseModel):
    stage: str = Field(default="", description="short stage name, e.g. 'Make the filling'; empty for a simple dish")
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
    who = "an image model" if visual.get("source") in ("bedrock", "ollama", "gemini") else "the person who filmed it"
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
        from botocore.config import Config
        # A whole recipe is long: room for it, and patience while a slower model writes it.
        settings = {"max_tokens": BEDROCK_MAX_OUTPUT}
        if "claude-haiku-5" not in model_id:  # newer Claude models reject a temperature
            settings["temperature"] = temperature
        model = BedrockModel(model_id=model_id, region_name=region,
                             boto_client_config=Config(read_timeout=600, retries={"max_attempts": 3}), **settings)
    return Agent(model=model, system_prompt=SYSTEM_PROMPT, tools=[tool(amount_for_gesture)],
                 callback_handler=None)


TRANSLATE_PROMPT = """You translate a home recipe from English into simple, natural Hindi (Devanagari) for a home cook.
Translate every text field: title, ingredient name, group and amount, filled_note, step stage, instruction, cue,
tips and unclear. Write only Hindi: no English words in Latin letters (write common words the way Hindi speakers
do: "मिक्सर", "कड़ाही"). Keep numbers as digits and fractions as 1/2, 1/4. Use Hindi cooking units: "छोटा चम्मच"
(tsp), "बड़ा चम्मच" (tbsp), "कटोरी", "चुटकी", "कप". Keep the same items in the same order, one for one.
Copy her_words exactly as given; do not translate or correct them. Keep times like 2:52 as they are.
Say "filled in" as "अंदाज़ से", bowl as "कटोरी", spoon as "चम्मच", pinch as "चुटकी".
Keep source, heat, heat_source and at_seconds unchanged. It is a recipe only: add nothing."""

TEXT_FIELDS_INGREDIENT = ("name", "group", "amount", "filled_note")
TEXT_FIELDS_STEP = ("stage", "instruction", "cue", "filled_note")
REPAIR_ROUNDS = 2  # times a model is shown its mistakes and asked to fix them

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")
SPICES = ("hing", "asafoetida", "haldi", "turmeric", "chilli", "chili", "garam masala", "masala", "salt", "sugar",
          "ajwain", "carom", "cumin", "jeera", "coriander powder", "amchur", "pepper", "cardamom", "clove",
          "हींग", "हल्दी", "मिर्च", "मसाला", "नमक", "चीनी", "अजवाइन", "जीरा")
VAGUE_AMOUNTS = ("a little", "little", "some", "a few", "few", "a piece", "a bunch", "to taste", "as needed",
                 "as required", "a lot", "plenty", "lots")
BIG_AMOUNTS = ("tbsp", "tablespoon", "cup", "handful", "palm", "both hands", "बड़ा चम्मच", "कप", "मुट्ठी")
# "2-3 spoons", "2 tsp", "3 चम्मच": two or more spoons of a spice from a hand reading is never right.
MANY_SPOONS = re.compile(r"(?<![\d/.])([2-9]|\d{2,})(\s*(-|–|to)\s*\d+)?\s*(spoons?|tsp|teaspoons?|चम्मच)", re.I)
# Things a step may use that must then be in the ingredient list, with words that count as naming them.
MUST_LIST = {"ginger": ("ginger", "adrak"), "garlic": ("garlic", "lahsun"), "green chilli": ("green chilli", "green chili", "hari mirch"),
             "onion": ("onion", "pyaz"), "coriander leaves": ("coriander", "dhaniya")}


def text_fields(r: Recipe):
    """(where, text) for every field a reader sees, except her own words."""
    yield "title", r.title
    for n, i in enumerate(r.ingredients, 1):
        for f in TEXT_FIELDS_INGREDIENT:
            yield f"ingredient {n} {f}", getattr(i, f) or ""
    for n, st in enumerate(r.steps, 1):
        for f in TEXT_FIELDS_STEP:
            yield f"step {n} {f}", getattr(st, f) or ""
    for n, t in enumerate(r.tips, 1):
        yield f"tip {n}", t
    for n, u in enumerate(r.unclear, 1):
        yield f"question {n}", u


SAME_ADD_S = 20.0  # seconds


def problems(r: Recipe, lang: str = "en") -> list[str]:
    """Rule breaks a model tends to make, found in code so they can be sent back to be fixed."""
    out = []
    wrong = DEVANAGARI if lang == "en" else LATIN
    for where, text in text_fields(r):
        if wrong.search(text):
            script = "Hindi (Devanagari)" if lang == "en" else "English (Latin letters)"
            want = "English" if lang == "en" else "Hindi"
            out.append(f"{where} has {script}: {text!r}. Write it in {want} only.")
    if lang == "en":
        # A sighting right next to something she named is usually that same thing, listed twice.
        named = [i for i in r.ingredients if i.source in ("said", "gesture", "told_later") and i.at_seconds is not None]
        for i in r.ingredients:
            if i.source != "on_screen" or i.at_seconds is None:
                continue
            near = [n for n in named if abs(n.at_seconds - i.at_seconds) <= SAME_ADD_S]
            if near:
                out.append(f"{i.name} ({mmss(i.at_seconds)}, seen on video) is {abs(near[0].at_seconds - i.at_seconds):.0f}s "
                           f"from {near[0].name}, which she named: it is almost certainly the same thing. Remove this "
                           f"entry. If you truly think a second, different thing went in, move it to unclear as a "
                           f"question instead.")
        listed = " ".join(i.name.lower() for i in r.ingredients)
        for name, words in MUST_LIST.items():
            used = [n + 1 for n, st in enumerate(r.steps) if any(w in st.instruction.lower() for w in words)]
            if used and not any(w in listed for w in words):
                out.append(f"Step {used[0]} uses {name}, but it is not in the ingredients: add it (source filled_in "
                           f"with a typical amount if she gave none, and ask her).")
        asked = " ".join(r.unclear).lower()
        for i in r.ingredients:
            name = i.name.lower()
            if (i.source == "gesture" and any(sp in name for sp in SPICES)
                    and (any(b in i.amount.lower() for b in BIG_AMOUNTS) or MANY_SPOONS.search(i.amount))):
                out.append(f"{i.name}: '{i.amount}' from a hand reading makes no sense for a spice. Fill a typical "
                           f"amount (source filled_in) and ask her.")
            amount = i.amount.lower().strip()
            if i.source != "told_later" and not re.search(r"\d", amount) and any(
                    amount == v or amount.startswith(v + " ") or amount.startswith(v + ",") for v in VAGUE_AMOUNTS):
                out.append(f"{i.name}: '{i.amount}' is not an amount a beginner can measure. Fill a typical amount "
                           f"from the reference recipe or common practice, keep her words after it (e.g. 'about "
                           f"1/4 spoon (she says a little)'), set source filled_in and ask her in unclear.")
            words = [w for w in re.findall(r"[a-z]+", name) if len(w) > 2 and w not in ("for", "the", "and", "fresh",
                                                                                        "powder", "seeds", "leaves")]
            if i.source in ("filled_in", "gesture") and words and not any(w in asked for w in words):
                out.append(f"{i.name} ({i.source}) has no question in unclear. Add one, with the filled-in amount.")
    return out


SECONDS = re.compile(r"\b(\d+(?:\.\d+)?)\s?(?:s|sec|secs|seconds|सेकंड)(?![A-Za-z\u0900-\u097F])")


def times_as_mmss(text: str) -> str:
    """'At 172.0s' -> 'At 2:52': models keep writing seconds however often they are told not to."""
    return SECONDS.sub(lambda m: f"{int(float(m.group(1)) // 60)}:{int(float(m.group(1)) % 60):02d}", text)


def tidy(r: Recipe) -> Recipe:
    r.unclear = [times_as_mmss(u) for u in r.unclear]
    for i in r.ingredients:  # the label says it already: "about 5 cloves (filled in)" -> "about 5 cloves"
        i.amount = re.sub(r"\s*\((?:filled in|filled-in|अंदाज़ से)[^)]*\)", "", i.amount).strip()
    for item in [*r.ingredients, *r.steps]:
        item.filled_note = times_as_mmss(item.filled_note) if item.filled_note else item.filled_note
    return r


def fix_until_clean(r: Recipe, agent, lang: str = "en", rounds: int = REPAIR_ROUNDS) -> Recipe:
    """Show the model its rule breaks and take its corrected recipe, a few times at most."""
    for _ in range(rounds):
        found = problems(r, lang)
        if not found:
            break
        print(f"  fixing {len(found)} problem(s) in the {'English' if lang == 'en' else 'Hindi'} version")
        reply = agent("Your recipe breaks these rules. Fix them and return the whole recipe again, changing "
                      "nothing else:\n- " + "\n- ".join(found[:40]), structured_output_model=Recipe)
        fixed = reply.structured_output
        if lang == "hi" and (len(fixed.ingredients) != len(r.ingredients) or len(fixed.steps) != len(r.steps)):
            break  # a fix must not add or drop items
        r = fixed
    r = tidy(r)
    left = problems(r, lang)
    if left:
        print(f"  {len(left)} problem(s) left in the {'English' if lang == 'en' else 'Hindi'} version: {left[0]}")
    return r


def make_translator(model_id: str, region: str | None, provider: str = "bedrock",
                    ollama_host: str = "http://localhost:11434"):
    """A Strands agent with no tools that turns the English recipe into Hindi."""
    agent = make_agent(model_id, region, 0.1, provider, ollama_host)
    from strands import Agent
    return Agent(model=agent.model, system_prompt=TRANSLATE_PROMPT, callback_handler=None)


def translate(recipe: Recipe, translator) -> Recipe:
    """The Hindi version: text from the translator, everything else (sources, times, heat, her words) from the
    English recipe, so a translation slip can't change what the recipe says or where it came from."""
    hi = None
    for _ in range(2):  # a model sometimes answers in text instead of the recipe form; ask once more
        result = translator("Translate this recipe into Hindi:\n" + recipe.model_dump_json(indent=1),
                            structured_output_model=Recipe)
        hi = result.structured_output
        if hi is not None:
            break
    if hi is None:
        raise ValueError("the model gave no Hindi recipe")
    if len(hi.ingredients) == len(recipe.ingredients) and len(hi.steps) == len(recipe.steps):
        hi = fix_until_clean(hi, translator, "hi")
    if len(hi.ingredients) != len(recipe.ingredients) or len(hi.steps) != len(recipe.steps):
        raise ValueError(f"the Hindi version has {len(hi.ingredients)} ingredients and {len(hi.steps)} steps; "
                         f"the English has {len(recipe.ingredients)} and {len(recipe.steps)}")
    out = recipe.model_copy(deep=True)
    out.title = hi.title_hindi or hi.title
    out.title_hindi = hi.title_hindi or hi.title
    for mine, theirs in zip(out.ingredients, hi.ingredients):
        for f in TEXT_FIELDS_INGREDIENT:
            setattr(mine, f, getattr(theirs, f))
    for mine, theirs in zip(out.steps, hi.steps):
        for f in TEXT_FIELDS_STEP:
            setattr(mine, f, getattr(theirs, f))
    out.tips, out.unclear = hi.tips, hi.unclear
    return out


MD_LABELS = {
    "en": {"ingredients": "Ingredients", "steps": "Steps", "tips": "Tips", "ask": "Ask her about",
           "says": "She says", "flame": "Flame", "watch": "Watch for", "filled": "Filled in",
           "src": {"gesture": "from her hands", "on_screen": "seen on video, not said", "told_later": "she told us later",
                   "filled_in": "filled in, not from her"},
           "heat": {"on_screen": "seen on video", "filled_in": "filled in", "said": "she said",
                    "told_later": "she told us later"},
           "levels": {}},
    "hi": {"ingredients": "सामग्री", "steps": "विधि", "tips": "सुझाव", "ask": "उनसे पूछें",
           "says": "उनके शब्द", "flame": "आँच", "watch": "ध्यान दें", "filled": "अंदाज़ से भरा",
           "src": {"gesture": "हाथ के इशारे से", "on_screen": "वीडियो में दिखा, बोला नहीं", "told_later": "बाद में बताया",
                   "filled_in": "अंदाज़ से भरा, उनका नहीं"},
           "heat": {"on_screen": "वीडियो में दिखा", "filled_in": "अंदाज़ से", "said": "उन्होंने बताया",
                    "told_later": "बाद में बताया"},
           "levels": {"off": "बंद", "low": "धीमी", "medium": "मध्यम", "high": "तेज़"}},
}


def grouped(items: list, key=lambda x: getattr(x, "group", "") if not isinstance(x, dict) else x.get("group", "")) -> list:
    """Ingredients with each group together, groups in the order they first appear (a model may list
    'For the filling' twice when she goes back to it)."""
    first: dict[str, int] = {}
    for n, it in enumerate(items):
        first.setdefault(key(it) or "", n)
    return sorted(items, key=lambda it: first[key(it) or ""])  # sorted() is stable: order inside a group kept


def to_markdown(r: Recipe, lang: str = "en") -> str:
    """The recipe as Markdown in one language. The English version leaves out her Hindi words;
    the Hindi version has them."""
    L = MD_LABELS[lang]

    def ts(x):
        return f" _({int(x // 60)}:{int(x % 60):02d})_" if x is not None else ""
    out = [f"# {r.title}", "", f"## {L['ingredients']}", ""]
    group = None
    for i in grouped(r.ingredients):
        if i.group and i.group != group:
            group = i.group
            out += ["", f"**{group}**", ""]
        mark = f" ({L['src'][i.source]})" if i.source in L["src"] else ""
        note = f": {i.filled_note}" if i.source == "filled_in" and i.filled_note else ""
        out.append(f"- **{i.name}**: {i.amount}{mark}{note}{ts(i.at_seconds)}")
    out += ["", f"## {L['steps']}", ""]
    stage = None
    for n, s in enumerate(r.steps, 1):
        if s.stage and s.stage != stage:
            stage = s.stage
            out += ["", f"**{stage}**", ""]
        tag = f" _({L['src'][s.source]})_" if s.source in ("on_screen", "told_later", "filled_in") else ""
        out.append(f"{n}. {s.instruction}{tag}{ts(s.at_seconds)}")
        if s.her_words and lang == "hi":
            out.append(f"    - {L['says']}: \"{s.her_words}\"")
        if s.heat:
            where = L["heat"].get(s.heat_source or "", "")
            out.append(f"    - {L['flame']}: {L['levels'].get(s.heat, s.heat)}" + (f" ({where})" if where else ""))
        if s.cue:
            out.append(f"    - {L['watch']}: {s.cue}")
        if s.filled_note:
            out.append(f"    - {L['filled']}: {s.filled_note}")
    if r.tips:
        out += ["", f"## {L['tips']}", ""] + [f"- {t}" for t in r.tips]
    if r.unclear:
        out += ["", f"## {L['ask']}", ""] + [f"- {u}" for u in r.unclear]
    return "\n".join(out) + "\n"


def update_notes(path: Path, unclear: list[str]) -> int:
    """Add each new open question to notes.json with an empty answer; keep everything already there."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "how": "Ask her these, write her answer (in any language) in 'answer', and run make_recipe.py again. "
               "Leave an answer empty if she isn't sure.",
        "answers": []}
    answered = [a for a in data.get("answers", []) if str(a.get("answer") or "").strip()]
    have = {str(a.get("about", "")).strip() for a in answered}
    new = [q for q in unclear if q.strip() and q.strip() not in have]
    data["answers"] = answered + [{"about": q, "answer": ""} for q in new]  # stale unanswered questions dropped
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(new)


def run(args: argparse.Namespace, agent=None, translator=None) -> Path:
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
    injected = agent is not None
    agent_translator = (lambda a, *_: a) if injected else (
        lambda a, m, ar, pr: make_translator(m, ar.region, pr, getattr(ar, "ollama_host", "http://localhost:11434")))
    chain = {"gemini": GEMINI_MODELS, "bedrock": BEDROCK_MODELS}.get(provider, [])
    tries = [model_id] + ([m for m in chain if m != model_id] if not injected else [])
    for n, model_id in enumerate(tries):
        if not injected:
            agent = make_agent(model_id, args.region, args.temperature, provider,
                               getattr(args, "ollama_host", "http://localhost:11434"))
        try:
            result = agent(prompt, structured_output_model=Recipe)
            break
        except Exception as e:
            if type(e).__name__ == "MaxTokensReachedException":
                raise SystemExit("The model ran out of room before finishing the recipe (its output cap). "
                                 "Try again, or use a bigger model / Bedrock.") from e
            if n + 1 < len(tries) and is_busy(e):
                print(f"  {model_id} is busy ({str(e)[:80]}); trying {tries[n + 1]}")
                continue
            raise
    recipe: Recipe = fix_until_clean(result.structured_output, agent, "en")
    (out_dir / "recipe.json").write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "recipe.md").write_text(to_markdown(recipe), encoding="utf-8")
    print(f"Recipe: {recipe.title} - {len(recipe.ingredients)} ingredients, {len(recipe.steps)} steps -> {out_dir / 'recipe.md'}")
    if not getattr(args, "no_hindi", False):
        try:
            translator = translator or agent_translator(agent, model_id, args, provider)
            hindi = translate(recipe, translator)
            (out_dir / "recipe_hi.json").write_text(hindi.model_dump_json(indent=2), encoding="utf-8")
            (out_dir / "recipe_hi.md").write_text(to_markdown(hindi, "hi"), encoding="utf-8")
            print(f"Hindi version: {hindi.title} -> {out_dir / 'recipe_hi.md'}")
        except Exception as e:  # the English recipe is already saved; a failed translation shouldn't lose it
            print(f"Hindi version not made: {type(e).__name__}: {str(e)[:300]}")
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
    p.add_argument("--no-hindi", action="store_true", help="skip the Hindi version (recipe_hi.json)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
