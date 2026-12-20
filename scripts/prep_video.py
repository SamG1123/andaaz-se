#!/usr/bin/env python3
"""Steady a shaky phone video before anything else reads it. Runs on your laptop, no AWS.

ffmpeg's built-in deshake filter smooths small camera shake, and the video is scaled
down so its long side is at most 1280 pixels (720p, portrait or landscape) so hand tracking
runs faster. The output has a constant frame rate: phones record a variable one, and the
hand timestamps are worked out from frame numbers, so a variable rate would make her hands
drift away from her words. The sound is kept as it is.

Output: <name>_steady.mp4 next to the input (or --out).

Example:
  python scripts/prep_video.py data/my_recording.mp4
  python scripts/prep_video.py data/my_recording.mp4 --no-stabilize     # only scale it
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def build_filter(stabilize: bool, width: int) -> str:
    parts = []
    if stabilize:
        # rx/ry = how far (pixels) the picture may move between frames; 32 covers a hand-held phone
        parts.append("deshake=rx=32:ry=32")
    # limit the long side, keep the aspect ratio, even size for the encoder, never upscale
    parts.append(f"scale='if(gte(iw,ih),min({width},iw),-2)':'if(gte(iw,ih),-2,min({width},ih))'")
    return ",".join(parts)


def run(args: argparse.Namespace) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Install it first (Part 1 of the guide).")
    src = Path(args.video)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_steady.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
           "-vf", build_filter(not args.no_stabilize, args.width),
           "-fps_mode", "cfr", "-r", str(getattr(args, "fps", 30)),
           # The copy is only read by the next steps, never uploaded: without stabilizing, the fastest preset
           # (2.5x quicker on a 60 s clip; bigger file) is the right trade.
           "-c:v", "libx264", "-preset", "veryfast" if not args.no_stabilize else "ultrafast", "-crf", "20",
           "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", str(out)]
    subprocess.run(cmd, check=True)
    print(f"Steady video: {out}")
    return out


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> None:
    utf8_output()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default=None)
    p.add_argument("--width", type=int, default=1280,
                   help="max size of the long side in pixels (default 1280, i.e. 720p)")
    p.add_argument("--fps", type=int, default=30, help="constant output frame rate (default 30)")
    p.add_argument("--no-stabilize", action="store_true", help="only scale, skip deshake")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
