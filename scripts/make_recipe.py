#!/usr/bin/env python3
"""Day 3: a Strands agent on Amazon Bedrock turns aligned.json into a beginner recipe.

Inputs in the clip's folder: aligned.json (her words + hand gestures), and if present
visual.json (flame level and pan, from watch_stove.py). Optional --reference: a text file
with a published recipe for the same dish, used only to fill gaps.

Every step and amount says where it came from:
  her_words  she said it            gesture   her hands showed it
  on_screen  the camera showed it   filled_in she didn't say it; filled from the reference
                                              or standard home-cooking practice, with the reason

Output: recipe.json (structured) and recipe.md (readable) in the same folder.

Example:
  python scripts/make_recipe.py out/test_clip --region us-east-1
  python scripts/make_recipe.py out/my_recording --region us-east-1 --reference data/reference_recipe.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, Field

from gestures import AMOUNTS, amount_for

DEFAULT_MODEL = "amazon.nova-lite-v1:0"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"  # local fallback; needs tool calling

SYSTEM_PROMPT = """You turn an elder's spoken Hindi cooking video into a recipe a nervous beginner can follow.
You get her words with timestamps, notes on what her hands showed when she used vague amounts,
and sometimes notes on what the camera showed (flame level, what is in the pan) and a reference recipe.
Rules:
- Write the recipe in simple English. Keep her own Hindi words for each step in her_words, copied exactly.
  Leave her_words empty for a step she never spoke.
- Keep her sensory cues (colour, smell, sound, texture: "jab tak ghee alag na ho jaye") as their own field. They matter more than times.
- For a vague amount with a hand gesture, call amount_for_gesture and use its answer, marked "about".
- Flame level: if the camera notes show it during a step, put it in heat and set heat_source "on_screen".
  The camera can be shaky, so trust a level only when notes near that time agree.
- Gaps: when a beginner could not go on without a missing detail (an amount, a time, a heat level, a step she
  skipped), fill it from the reference recipe if one is given, otherwise from standard home practice for this dish.
  Mark it source "filled_in" and say in filled_note what you added and where from. Keep fills small and few.
- Never present a filled-in detail as hers. Never invent what she did; if you can't fill it sensibly, add it to unclear.
- Keep the order she cooks in."""


class Ingredient(BaseModel):
    name: str = Field(description="ingredient in English, Hindi name in brackets if she said it")
    amount: str = Field(description="amount as she said it, or the gesture-based estimate starting with 'about'")
    source: Literal["said", "gesture", "filled_in", "unknown"] = Field(
        description="'said' if she said it, 'gesture' if from her hands, 'filled_in' if you filled it, 'unknown'")
    filled_note: str | None = Field(default=None, description="for filled_in: what you added and where from")
    at_seconds: float | None = Field(default=None, description="when in the video she mentions it")


class Step(BaseModel):
    instruction: str = Field(description="one clear action for a beginner")
    her_words: str = Field(description="her exact Hindi words for this step")
    cue: str | None = Field(default=None, description="what to look, smell or listen for before moving on")
    heat: Literal["off", "low", "medium", "high"] | None = Field(default=None, description="flame level for this step")
    heat_source: Literal["said", "on_screen", "filled_in"] | None = None
    source: Literal["her_words", "on_screen", "filled_in"] = Field(
        default="her_words", description="where the step itself comes from")
    filled_note: str | None = Field(default=None, description="for anything filled_in: what and where from")
    at_seconds: float | None = None


class Recipe(BaseModel):
    title: str
    title_hindi: str | None = None
    ingredients: list[Ingredient]
    steps: list[Step]
    tips: list[str] = Field(default_factory=list)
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


def visual_lines(visual: dict | None) -> list[str]:
    if not visual:
        return []
    notes = [n for n in visual.get("notes", []) if n.get("heat") not in (None, "", "unknown") or n.get("pan")]
    if not notes:
        return []
    who = "an image model" if visual.get("source") == "bedrock" else "the person who filmed it"
    out = ["", f"What the camera shows (noted by {who}; she did not say these):"]
    for n in notes:
        heat = n.get("heat") if n.get("heat") not in (None, "") else "unknown"
        pan = f", pan: {n['pan']}" if n.get("pan") else ""
        out.append(f"[{float(n['t']):.1f}s] flame: {heat}{pan}")
    return out


def build_prompt(aligned: dict, visual: dict | None = None, reference: str | None = None) -> str:
    lines = ["Her words, in order (seconds from the start):"]
    for s in aligned["segments"]:
        lines.append(f"[{s['start']:.1f}s] {s['text']}")
        for n in s.get("cues", []):
            c = aligned["cues"][n]
            lines.append(f"    -> at {c['start']:.1f}s she says '{c['phrase']}' and her hand shows: {c['gesture']} "
                         f"(seen in {c['frames_seen']} frames, agreement {c['agreement']})")
    lines += visual_lines(visual)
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

    if provider == "ollama":
        from strands.models.ollama import OllamaModel
        model = OllamaModel(host=ollama_host, model_id=model_id, temperature=temperature)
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
        mark = {"gesture": " (from her hands)", "filled_in": " (filled in, not from her)"}.get(i.source, "")
        note = f": {i.filled_note}" if i.source == "filled_in" and i.filled_note else ""
        out.append(f"- **{i.name}**: {i.amount}{mark}{note}{ts(i.at_seconds)}")
    out += ["", "## Steps", ""]
    for n, s in enumerate(r.steps, 1):
        tag = {"on_screen": " _(seen on video)_", "filled_in": " _(filled in, not from her)_"}.get(s.source, "")
        out.append(f"{n}. {s.instruction}{tag}{ts(s.at_seconds)}")
        if s.her_words:
            out.append(f"    - She says: \"{s.her_words}\"")
        if s.heat:
            where = {"on_screen": "seen on video", "filled_in": "filled in", "said": "she said"}.get(s.heat_source or "", "")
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


def run(args: argparse.Namespace, agent=None) -> Path:
    out_dir = Path(args.out_dir)
    aligned = json.loads((out_dir / "aligned.json").read_text(encoding="utf-8"))
    vpath = out_dir / "visual.json"
    visual = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else None
    ref = getattr(args, "reference", None)
    reference = Path(ref).read_text(encoding="utf-8") if ref else None
    prompt = build_prompt(aligned, visual, reference)
    (out_dir / "recipe_prompt.txt").write_text(prompt, encoding="utf-8")
    provider = getattr(args, "provider", "bedrock")
    model_id = args.model
    if provider == "ollama" and model_id == DEFAULT_MODEL:
        model_id = DEFAULT_OLLAMA_MODEL
    agent = agent or make_agent(model_id, args.region, args.temperature, provider,
                                getattr(args, "ollama_host", "http://localhost:11434"))
    result = agent(prompt, structured_output_model=Recipe)
    recipe: Recipe = result.structured_output
    (out_dir / "recipe.json").write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "recipe.md").write_text(to_markdown(recipe), encoding="utf-8")
    print(f"Recipe: {recipe.title} - {len(recipe.ingredients)} ingredients, {len(recipe.steps)} steps -> {out_dir / 'recipe.md'}")
    return out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", help="folder with aligned.json")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Bedrock model id (default {DEFAULT_MODEL})")
    p.add_argument("--region", default=None, help="AWS region (default: your AWS config)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--provider", choices=["bedrock", "ollama"], default="bedrock",
                   help="bedrock (default) or ollama: run the same Strands agent on a local model if AWS is unavailable")
    p.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama server address (with --provider ollama)")
    p.add_argument("--reference", default=None, help="text file with a published recipe for the same dish, to fill gaps")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
