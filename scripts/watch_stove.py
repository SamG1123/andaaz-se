#!/usr/bin/env python3
"""Notes on what the camera shows but she doesn't say: flame level and what's in the pan.

Step 1 (laptop, no AWS): pick the sharpest frame in every few seconds. A shaky camera
blurs many frames, so blurry ones are skipped. Frames go to <out>/frames/.

Step 2, one of:
  --describe   Amazon Bedrock (Nova Lite, which can read images) looks at the frames and writes
               visual.json: flame level and the pan's state at each time.
  (default)    without --describe, visual.json is written with blanks for you to fill in by
               watching the video. Fill only the moments that matter; leave the rest blank.

make_recipe.py reads visual.json and marks these details "seen on video", not as her words.

Examples:
  python scripts/watch_stove.py data/my_recording_steady.mp4 --out out/my_recording
  python scripts/watch_stove.py data/my_recording_steady.mp4 --out out/my_recording --describe --region us-east-1
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HEATS = ["off", "low", "medium", "high", "unknown"]
DEFAULT_MODEL = "amazon.nova-lite-v1:0"

DESCRIBE_PROMPT = """These are frames from a home cooking video, each labelled with its time in seconds.
For each frame, look at the stove and the pan. Answer with a JSON array only, one object per frame:
{"t": <seconds>, "heat": "off" | "low" | "medium" | "high" | "unknown", "pan": "<what is in the pan and how it looks, under 15 words>", "evidence": "<what you saw that shows the heat, under 12 words>"}
Judge heat from the flame size and colour, or a dial or induction display if one shows. Use "unknown" when the flame or display is not visible. Do not guess."""


def sharpness(gray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_frames(video: str, frames_dir: Path, every: float, min_sharp: float, width: int = 768) -> list[dict]:
    """The sharpest frame in each window of `every` seconds, skipping windows where all are blurred."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Can't open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_dir.mkdir(parents=True, exist_ok=True)
    picked, best, window, idx = [], None, 0, 0

    def flush(b):
        if b and b[0] >= min_sharp:
            score, t, frame = b
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(h * width / w)))
            name = f"t_{int(round(t)):05d}.jpg"
            cv2.imwrite(str(frames_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            picked.append({"t": round(t, 1), "file": f"frames/{name}", "sharpness": round(score, 1)})

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        w = int(t // every)
        if w != window:
            flush(best)
            best, window = None, w
        if idx % 3:  # every third frame is plenty to find a sharp one
            continue
        small = cv2.cvtColor(cv2.resize(frame, (320, int(frame.shape[0] * 320 / frame.shape[1]))), cv2.COLOR_BGR2GRAY)
        s = sharpness(small)
        if best is None or s > best[0]:
            best = (s, t, frame.copy())
    flush(best)
    cap.release()
    return picked


def parse_json_array(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def to_seconds(value, default: float = -1.0) -> float:
    """The model's "t" as a number; it sometimes writes 5, "5.0" or "5s". Anything else gives default."""
    try:
        return float(value)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(m.group(0)) if m else default


def clean(note: dict) -> dict:
    heat = str(note.get("heat", "unknown")).lower().strip()
    return {"t": to_seconds(note.get("t"), 0.0), "heat": heat if heat in HEATS else "unknown",
            "pan": str(note.get("pan", ""))[:120], "evidence": str(note.get("evidence", ""))[:120]}


def describe(frames: list[dict], out_dir: Path, client, model_id: str, batch: int = 8) -> list[dict]:
    notes = []
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        content = [{"text": DESCRIBE_PROMPT}]
        for f in chunk:
            content.append({"text": f"Frame at {f['t']} seconds:"})
            content.append({"image": {"format": "jpeg", "source": {"bytes": (out_dir / f["file"]).read_bytes()}}})
        resp = client.converse(modelId=model_id, messages=[{"role": "user", "content": content}],
                               inferenceConfig={"temperature": 0.0, "maxTokens": 1500})
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        got = {round(to_seconds(n.get("t")), 1): clean(n) for n in parse_json_array(text)}
        for f in chunk:  # one note per frame we sent, even if the model skipped one
            notes.append(got.get(f["t"], {"t": f["t"], "heat": "unknown", "pan": "", "evidence": ""}))
    return notes


def run(args: argparse.Namespace, client=None) -> Path:
    out_dir = Path(args.out)
    frames = pick_frames(args.video, out_dir / "frames", args.every, args.min_sharp)
    (out_dir / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
    print(f"Kept {len(frames)} sharp frames in {out_dir / 'frames'}")
    visual = out_dir / "visual.json"
    if args.describe:
        if client is None:
            import boto3
            client = boto3.Session(region_name=args.region).client("bedrock-runtime")
        notes = describe(frames, out_dir, client, args.model)
        data = {"source": "bedrock", "notes": notes}
    elif visual.exists():
        print(f"{visual} already exists; left it as it is.")
        return visual
    else:
        data = {"source": "you", "how": "Fill heat (off, low, medium, high) and pan where you can see them. "
                                         "Leave heat null and pan empty for moments that don't matter.",
                "notes": [{"t": f["t"], "frame": f["file"], "heat": None, "pan": ""} for f in frames]}
    visual.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    seen = sum(1 for n in data["notes"] if n.get("heat") not in (None, "unknown"))
    print(f"Wrote {visual} ({seen} moments with a flame level)")
    return visual


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True, help="the clip's output folder, e.g. out/my_recording")
    p.add_argument("--every", type=float, default=5.0, help="one frame per this many seconds (default 5)")
    p.add_argument("--min-sharp", type=float, default=40.0, help="skip frames blurrier than this (default 40)")
    p.add_argument("--describe", action="store_true", help="ask Bedrock to read the frames (needs AWS)")
    p.add_argument("--region", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
