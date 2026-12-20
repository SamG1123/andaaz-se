#!/usr/bin/env python3
"""Run the whole pipeline on one video, on your laptop, with one command.

  1. prep     720p, constant frame rate (add --stabilize to also steady a shaky video; slow)
  2. words    her Hindi words with times: faster-whisper locally, or --transcribe aws
  3. hands    MediaPipe hand points
  4. stove    sharp frames, the knob close-ups, and visual.json (heat, things added): filled by an
              image model with --vision, else left for you to fill
  5. align    her vague amounts matched with what she said and what her hands showed
  6. recipe   the Strands agent writes the recipe: --provider ollama (local) or bedrock (AWS).
              Skipped, with the reason, if the model isn't there.
  7. cookbook cookbook_en.pdf and cookbook_hi.pdf: the recipe as a cookbook page, one language each
  8. page     index.html: open it in a browser

Any video: with a Gemini key in .env (GEMINI_API_KEY), the defaults read the stove frames and write the recipe
with Gemini, so nothing needs filling in by hand. Without one, it runs locally (Ollama) and leaves visual.json
for you. Her vague amounts are matched for Hindi speech; --language sets the spoken language.

Steps whose output already exists are not run again, so you can stop and go on later, or fill
visual.json / notes.json and rerun: only align, recipe and page run again. --redo STEP reruns one.

Examples:
  python scripts/run_local.py data/my_halwa.mp4 --provider ollama
  python scripts/run_local.py data/my_halwa.mp4 --knob-box 950,380,420,360 --knob-at 480 \\
      --knob "the knob left of the label; off = pointer right, high = up, low = left"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from argparse import Namespace
from pathlib import Path

import align
import hand_landmarks
import make_cookbook
import make_page
import make_recipe
import prep_video
import transcribe_clip
import transcribe_local
import watch_stove

STEPS = ["prep", "words", "hands", "stove", "align", "recipe", "cookbook", "page"]


def ollama_models(host: str) -> list[str] | None:
    """Names of the models the local Ollama server has, or None if it isn't running."""
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=3) as r:
            return [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return None


def has_model(names: list[str], wanted: str) -> bool:
    return any(n == wanted or n == f"{wanted}:latest" or n.split(":")[0] == wanted for n in names)


def recipe_ready(args) -> tuple[bool, str]:
    """Can the recipe step run? (yes/no, and the reason when not)."""
    if args.provider == "bedrock":
        return True, ""
    if args.provider == "gemini":
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return True, ""
        return False, ("no Gemini key. Get one at aistudio.google.com, then put a line GEMINI_API_KEY=... "
                       "in a file named .env in the project folder (it is git-ignored), and rerun.")
    model = args.model or make_recipe.DEFAULT_OLLAMA_MODEL
    names = ollama_models(args.ollama_host)
    if names is None:
        return False, f"Ollama isn't running at {args.ollama_host}. Start the Ollama app, then rerun."
    if not has_model(names, model):
        return False, f"Ollama doesn't have {model}. Run: ollama pull {model}  (then rerun this)"
    return True, ""


def default_steps() -> dict:
    return {"prep": prep_video.run, "words_local": transcribe_local.run, "words_aws": transcribe_clip.run,
            "hands": hand_landmarks.run, "stove": watch_stove.run, "align": align.run,
            "recipe": make_recipe.run, "cookbook": make_cookbook.run, "page": make_page.run}


def run(args: argparse.Namespace, steps: dict | None = None) -> Path:
    steps = steps or default_steps()
    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"File not found: {video}")
    name = video.stem.removesuffix("_steady")
    out = Path(args.out) if args.out else Path("out") / name
    out.mkdir(parents=True, exist_ok=True)
    redo = set(STEPS if "all" in (args.redo or []) else (args.redo or []))
    done: list[str] = []

    def step(key: str, label: str, needed: Path | None, fn) -> None:
        if needed is not None and needed.exists() and key not in redo:
            print(f"[{key}] already done ({needed.name}), skipping. --redo {key} runs it again.")
            return
        print(f"[{key}] {label}...")
        t0 = time.time()
        fn()
        done.append(key)
        print(f"[{key}] done in {time.time() - t0:.0f}s")

    steady = out / f"{name}_steady.mp4"
    step("prep", "making a 720p, constant frame rate copy" + (" and steadying it" if args.stabilize else ""), steady,
         lambda: steps["prep"](Namespace(video=str(video), out=str(steady), width=1280, fps=30,
                                         no_stabilize=not args.stabilize)))
    if args.transcribe == "aws":
        step("words", "Amazon Transcribe (hi-IN)", out / "words.json",
             lambda: steps["words_aws"](Namespace(video=str(steady), bucket=args.bucket, region=args.region,
                                                  language="hi-IN", prefix="andaaz-se", out=str(out), speakers=0,
                                                  no_extract=False, poll=5.0, timeout=1800.0)))
    else:
        step("words", f"faster-whisper {args.whisper} (local)", out / "words.json",
             lambda: steps["words_local"](Namespace(video=str(steady), out=str(out), model=args.whisper,
                                                    language=args.language)))
    step("hands", "finding her hands", out / "hands.jsonl",
         lambda: steps["hands"](Namespace(video=str(steady), model=str(hand_landmarks.DEFAULT_MODEL), out=str(out),
                                          stride=2, num_hands=2, min_conf=0.5, preview=False)))
    step("stove", "picking sharp frames" + (f" and reading them ({args.vision})" if args.vision != "none" else ""),
         out / "frames.json",
         lambda: steps["stove"](Namespace(video=str(steady), out=str(out), every=3.0, min_sharp=40.0,
                                          describe=args.vision != "none", provider=args.vision if args.vision != "none"
                                          else "bedrock", ollama_host=args.ollama_host, region=args.region,
                                          model=watch_stove.DEFAULT_MODEL, knob=args.knob, knob_box=args.knob_box,
                                          knob_at=args.knob_at, find_knob=False, at=None)))
    step("align", "matching her words with her hands", None,
         lambda: steps["align"](Namespace(out_dir=str(out), video=str(steady), debug=False)))
    ready, why = recipe_ready(args)
    if ready:
        step("recipe", f"writing the recipe ({args.provider})", None,
             lambda: steps["recipe"](Namespace(out_dir=str(out), model=args.model or make_recipe.DEFAULT_MODEL,
                                               region=args.region, temperature=0.2, provider=args.provider,
                                               ollama_host=args.ollama_host, reference=args.reference)))
    else:
        print(f"[recipe] skipped: {why}")
    if (out / "recipe.json").exists():
        try:
            step("cookbook", "printing the cookbook pages (English and Hindi PDFs)", None,
                 lambda: steps["cookbook"](Namespace(out_dir=str(out), video=str(steady))))
        except SystemExit as e:
            print(f"[cookbook] skipped: {e}")
    step("page", "building the results page", None,
         lambda: steps["page"](Namespace(out_dir=str(out), video=str(steady))))
    print(f"\nOpen {(out / 'index.html').resolve()} in a browser.")
    if not ready:
        print("The page shows what the video gave so far; the recipe appears once the recipe step can run.")
    return out


def main(argv=None) -> None:
    make_page.utf8_output()
    make_recipe.load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default=None, help="output folder (default out/<video name>)")
    p.add_argument("--stabilize", action="store_true", help="steady a shaky video first (slow: about 4x the video length)")
    p.add_argument("--transcribe", choices=["local", "aws"], default="local",
                   help="local (faster-whisper, default) or aws (Amazon Transcribe; needs --bucket)")
    p.add_argument("--bucket", default=None, help="S3 bucket, for --transcribe aws")
    p.add_argument("--whisper", default="medium", help="faster-whisper model: small, medium (default) or large-v3")
    p.add_argument("--language", default="hi", help="spoken language for the transcript: hi (default), en, ... or auto")
    p.add_argument("--vision", choices=["auto", "none", "gemini", "bedrock", "ollama"], default="auto",
                   help="image model to read the stove frames. auto (default): gemini if there is a key, else none "
                        "(you fill visual.json)")
    p.add_argument("--provider", choices=["auto", "gemini", "ollama", "bedrock"], default="auto",
                   help="model for the recipe. auto (default): gemini if there is a key in .env, else ollama (local)")
    p.add_argument("--model", default=None,
                   help="recipe model id (default qwen2.5:3b on Ollama, gemini-3.5-flash-lite on Gemini, Nova Lite on Bedrock)")
    p.add_argument("--ollama-host", default="http://localhost:11434")
    p.add_argument("--region", default=None, help="AWS region, for the AWS options")
    p.add_argument("--reference", default=None, help="a published recipe for the same dish, to fill gaps")
    p.add_argument("--knob", default=None, help="how the stove knob works (see watch_stove.py)")
    p.add_argument("--knob-box", default=None, help="X,Y,W,H of the knob (see watch_stove.py --find-knob)")
    p.add_argument("--knob-at", type=float, default=None, help="the second the knob box was read at")
    p.add_argument("--redo", action="append", choices=STEPS + ["all"], help="run a finished step again")
    args = p.parse_args(argv)
    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if args.provider == "auto":
        args.provider = "gemini" if has_key else "ollama"
    if args.vision == "auto":
        args.vision = "gemini" if has_key else "none"
    print(f"Recipe model: {args.provider}. Stove frames read by: {args.vision if args.vision != 'none' else 'you'}.")
    if args.transcribe == "aws" and not args.bucket:
        p.error("--transcribe aws needs --bucket")
    if args.provider in ("bedrock", "gemini") and args.model is None:
        args.model = make_recipe.DEFAULT_MODEL  # make_recipe swaps in the Gemini default
    run(args)


if __name__ == "__main__":
    main()
