#!/usr/bin/env python3
"""Run MediaPipe Hand Landmarker over a cooking clip and save hand points per frame.

Output (in --out, default out/<clip name>/):
  hands.jsonl        one line per processed frame:
                     {"frame": 120, "t": 4.0, "hands": [{"handedness": "Right", "score": 0.97,
                       "landmarks": [[x, y, z] x 21], "world": [[x, y, z] x 21]}]}
                     x and y are 0..1 across the frame; world points are in metres around the hand.
  hands_summary.json frame count, fps, how many frames had hands, and the time spans with hands
  hands_preview.mp4  (with --preview) the clip with the hand points drawn, to eyeball the result

Example:
  python scripts/hand_landmarks.py data/test_clip.mp4 --stride 2 --preview
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")  # from Google's MediaPipe docs
DEFAULT_MODEL = Path("models/hand_landmarker.task")


def default_out(video: Path) -> Path:
    """out/<clip name>, with prep_video's _steady suffix dropped so every script shares one folder."""
    return Path("out") / video.stem.removesuffix("_steady")

# MediaPipe's 21-point hand: wrist, then 4 points per finger (thumb, index, middle, ring, pinky).
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ensure_model(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand model to {path}")
    part = path.with_name(path.name + ".part")  # an interrupted download never looks like a model
    try:
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def make_landmarker(model: Path, num_hands: int, min_conf: float):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, rgb, t_ms: int) -> list[dict]:
    """Run one frame and return plain dicts, so the rest of the pipeline never touches MediaPipe types."""
    import mediapipe as mp
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, t_ms)
    hands = []
    for i, points in enumerate(result.hand_landmarks):
        cat = result.handedness[i][0] if i < len(result.handedness) and result.handedness[i] else None
        world = result.hand_world_landmarks[i] if i < len(result.hand_world_landmarks) else []
        hands.append({
            "handedness": cat.category_name if cat else None,
            "score": round(float(cat.score), 4) if cat else None,
            "landmarks": [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in points],
            "world": [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in world],
        })
    return hands


def draw(frame_bgr, hands: list[dict]) -> None:
    import cv2
    h, w = frame_bgr.shape[:2]
    for hand in hands:
        pts = [(int(x * w), int(y * h)) for x, y, _ in hand["landmarks"]]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame_bgr, pts[a], pts[b], (0, 200, 0), 2)
        for p in pts:
            cv2.circle(frame_bgr, p, 3, (0, 0, 255), -1)
        if pts and hand.get("handedness"):
            cv2.putText(frame_bgr, hand["handedness"], (pts[0][0], pts[0][1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def spans_with_hands(rows: list[dict], gap: float) -> list[list[float]]:
    """Merge frames that have hands into [start, end] time spans (seconds)."""
    spans: list[list[float]] = []
    for r in rows:
        if not r["hands"]:
            continue
        if spans and r["t"] - spans[-1][1] <= gap:
            spans[-1][1] = r["t"]
        else:
            spans.append([r["t"], r["t"]])
    return [[round(a, 3), round(b, 3)] for a, b in spans]


def run(args: argparse.Namespace, landmarker=None, detect_fn=detect) -> Path:
    import cv2

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = Path(args.out) if args.out else default_out(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    if landmarker is None:
        landmarker = make_landmarker(ensure_model(Path(args.model)), args.num_hands, args.min_conf)

    writer = None
    if args.preview:
        writer = cv2.VideoWriter(str(out_dir / "hands_preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / args.stride, (width, height))

    rows: list[dict] = []
    frame_idx = -1
    last_ms = -1
    with open(out_dir / "hands.jsonl", "w", encoding="utf-8") as f:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % args.stride:
                continue
            # Time from the frame number: MediaPipe needs strictly increasing milliseconds.
            t_ms = max(int(round(frame_idx * 1000.0 / fps)), last_ms + 1)
            last_ms = t_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = detect_fn(landmarker, rgb, t_ms)
            row = {"frame": frame_idx, "t": round(t_ms / 1000.0, 3), "hands": hands}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            if writer is not None:
                draw(frame, hands)
                writer.write(frame)
            if len(rows) % 100 == 0:
                print(f"  frame {frame_idx}/{total or '?'}")
    cap.release()
    if writer is not None:
        writer.release()
    if hasattr(landmarker, "close"):
        landmarker.close()

    with_hands = sum(1 for r in rows if r["hands"])
    summary = {
        "video": str(video), "fps": fps, "frames_in_video": total, "stride": args.stride,
        "frames_processed": len(rows), "frames_with_hands": with_hands,
        "duration_s": round((frame_idx + 1) / fps, 3) if frame_idx >= 0 else 0,
        "spans_with_hands": spans_with_hands(rows, gap=max(0.5, 2 * args.stride / fps)),
    }
    (out_dir / "hands_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done: hands found in {with_hands} of {len(rows)} frames -> {out_dir / 'hands.jsonl'}")
    return out_dir


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> None:
    utf8_output()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="path to the cooking clip")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="hand_landmarker.task path (downloaded if missing)")
    p.add_argument("--out", default=None, help="output folder (default out/<clip name>)")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame (2 halves the work)")
    p.add_argument("--num-hands", type=int, default=2)
    p.add_argument("--min-conf", type=float, default=0.5, help="detection/tracking confidence (0-1)")
    p.add_argument("--preview", action="store_true", help="also write hands_preview.mp4 with points drawn")
    args = p.parse_args(argv)
    if args.stride < 1:
        p.error("--stride must be 1 or more")
    run(args)


if __name__ == "__main__":
    main()
