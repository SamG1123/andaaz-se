#!/usr/bin/env python3
"""Day 3: picks up videos uploaded from the web page and runs the whole pipeline.

The upload page (lambda/app.py) puts videos at s3://BUCKET/uploads/<id>.mp4.
This worker watches that folder and for each new video:
  1. downloads it and steadies it (prep_video.py)
  2. Transcribe in Hindi (transcribe_clip.py)
  3. MediaPipe hand points (hand_landmarks.py)
  4. flame level and pan from sharp frames, read by Bedrock (watch_stove.py)
  5. aligns words and hands (align.py)
  6. writes the recipe with Bedrock (make_recipe.py)
  7. uploads results/<id>/recipe.json (+ .md, stills)
and keeps results/<id>/status.json up to date, which the page polls.

Example:
  python scripts/worker.py --bucket andaaz-se-<yourname> --region us-east-1
  python scripts/worker.py --bucket ... --once      # one pass, then exit
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from argparse import Namespace
from pathlib import Path

import align
import hand_landmarks
import make_recipe
import prep_video
import transcribe_clip
import watch_stove


def put_json(s3, bucket: str, key: str, data: dict) -> None:
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                  ContentType="application/json; charset=utf-8")


def exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def pending_uploads(s3, bucket: str) -> list[str]:
    ids = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="uploads/"):
        for obj in page.get("Contents", []):
            name = obj["Key"].split("/", 1)[1]
            if not name.endswith(".mp4"):
                continue
            vid = name[:-4]
            if not exists(s3, bucket, f"results/{vid}/status.json"):
                ids.append(vid)
    return ids


def process(vid: str, args, s3, steps=None) -> None:
    steps = steps or {"prep": prep_video.run, "transcribe": transcribe_clip.run, "hands": hand_landmarks.run,
                      "stove": watch_stove.run, "align": align.run, "recipe": make_recipe.run}
    status_key = f"results/{vid}/status.json"
    work = Path(args.work) / vid
    work.mkdir(parents=True, exist_ok=True)
    video = work / f"{vid}.mp4"

    def status(state, **extra):
        put_json(s3, args.bucket, status_key, {"id": vid, "status": state, "updated": time.time(), **extra})
        print(f"[{vid}] {state}")

    try:
        status("downloading")
        s3.download_file(args.bucket, f"uploads/{vid}.mp4", str(video))
        status("steadying the video")
        steady = work / f"{vid}_steady.mp4"
        steps["prep"](Namespace(video=str(video), out=str(steady), width=1280, fps=30, no_stabilize=False))
        video = steady
        status("listening to her words")
        steps["transcribe"](Namespace(video=str(video), bucket=args.bucket, region=args.region, language="hi-IN",
                                      prefix="andaaz-se", out=str(work), speakers=0, no_extract=False,
                                      poll=5.0, timeout=1800.0))
        status("watching her hands")
        steps["hands"](Namespace(video=str(video), model=args.model_path, out=str(work), stride=2,
                                 num_hands=2, min_conf=0.5, preview=False))
        status("watching the stove")
        steps["stove"](Namespace(video=str(video), out=str(work), every=3.0, min_sharp=40.0, describe=True,
                                 region=args.region, model=args.bedrock_model))
        status("matching words and gestures")
        steps["align"](Namespace(out_dir=str(work), video=str(video), debug=False))
        status("writing the recipe")
        steps["recipe"](Namespace(out_dir=str(work), model=args.bedrock_model, region=args.region, temperature=0.2,
                                  reference=None))

        stills = [p.name for p in sorted(work.glob("cue_*.jpg")) + sorted(work.glob("add_*.jpg"))]
        for f in ["recipe.json", "recipe.md", "aligned.json", "transcript.txt", "visual.json", "notes.json"] + stills:
            path = work / f
            if path.exists():
                ctype = {".jpg": "image/jpeg", ".json": "application/json; charset=utf-8"}.get(
                    path.suffix, "text/plain; charset=utf-8")
                s3.upload_file(str(path), args.bucket, f"results/{vid}/{f}", ExtraArgs={"ContentType": ctype})
        status("done")
    except KeyboardInterrupt:  # Ctrl+C: don't leave the page waiting on a step that will never finish
        status("failed", error="the worker was stopped while processing this video; upload it again")
        raise
    except (Exception, SystemExit) as e:  # steps call sys.exit on errors; keep going with the next upload
        traceback.print_exc()
        status("failed", error=(str(e) or type(e).__name__)[:300])


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> None:
    utf8_output()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", required=True)
    p.add_argument("--region", default=None)
    p.add_argument("--work", default="work", help="local folder for downloads and outputs")
    p.add_argument("--model-path", default=str(hand_landmarks.DEFAULT_MODEL))
    p.add_argument("--bedrock-model", default=make_recipe.DEFAULT_MODEL)
    p.add_argument("--every", type=float, default=10.0, help="seconds between checks")
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)

    import boto3
    s3 = boto3.Session(region_name=args.region).client("s3")
    print(f"Watching s3://{args.bucket}/uploads/ (Ctrl+C to stop)")
    while True:
        for vid in pending_uploads(s3, args.bucket):
            process(vid, args, s3)
        if args.once:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
