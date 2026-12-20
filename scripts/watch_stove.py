#!/usr/bin/env python3
"""Notes on what the camera shows but she doesn't say: the heat, what's in the pan, and
anything she adds without naming it.

Step 1 (laptop, no AWS): pick the sharpest frame in every few seconds. A shaky camera
blurs many frames, so blurry ones are skipped. Frames go to <out>/frames/.

Step 2, one of:
  --describe   an image model looks at the frames and writes visual.json: the heat, the pan,
               and whether something is being added (and what it looks like, and how).
               Amazon Bedrock (Nova Lite) by default; --provider ollama uses a local vision
               model (e.g. qwen2.5vl) if AWS is unavailable.
  (default)    visual.json is written with blanks for you to fill in by watching the video.
               Fill only the moments that matter; leave the rest blank.

Flame hidden, knob visible? Tell it how your knob works and where it is:
  1. python scripts/watch_stove.py VIDEO --out OUT --find-knob --at 300
     writes OUT/knob_finder.jpg, the frame at 300 s with a pixel grid, to read the knob's box from.
  2. add  --knob-box X,Y,W,H  (pixels in the video) and
          --knob "the knob left of the yellow label; off = bar upright; high = bar flat; low = bar upright again"
     Each frame then goes to the model with a close-up of the knob and your description.
  Hand-held camera? Add --knob-at 300 (the second the box was read at). The box is then
  found again in every frame by matching what it showed at that moment, so it follows the
  stove as the camera moves. Box the knob together with something distinctive next to it
  (a label, the other knob's edge), so it isn't confused with the stove's other knob.

Heat is a setting: she turns the knob and leaves it. make_recipe.py carries each reading
forward until the next one, so you only need to note the moments she changes it.

make_recipe.py reads visual.json and marks these details "seen on video", not as her words.
align.py (run it after this) reads the hands at each "adding" moment to estimate the amount.

Examples:
  python scripts/watch_stove.py data/my_recording_steady.mp4 --out out/my_recording
  python scripts/watch_stove.py data/my_recording_steady.mp4 --out out/my_recording --describe --region us-east-1 \\
      --knob-box 880,610,120,120 --knob "off = pointing up; high = turned left; low = pointing down"
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
from pathlib import Path

HEATS = ["off", "low", "medium", "high", "unknown"]
KNOWN_HEATS = {"off", "low", "medium", "high"}
HEAT_FROM = ["flame", "knob", "display", "none"]
# Bedrock model that reads the frames (needs images); ANDAAZ_VISION_MODEL picks another.
DEFAULT_MODEL = os.environ.get("ANDAAZ_VISION_MODEL") or "us.amazon.nova-2-lite-v1:0"
DEFAULT_OLLAMA_VISION = "qwen2.5vl:7b"
DEFAULT_GEMINI_VISION = "gemini-3.5-flash-lite"  # cloud fallback while AWS is unavailable; key in GEMINI_API_KEY
GEMINI_VISION_FALLBACKS = ["gemini-3.7-flash", "gemini-3.5-flash"]  # when the first is overloaded or out of quota
SHAKE_WINDOW_S = 10.0  # a lone odd reading this close to agreeing neighbours is camera shake
KNOB_CROP_MIN = 256  # knob close-ups are scaled up to at least this many pixels wide
KNOB_CROP_MAX = 512  # ...and down to at most this, to keep requests small
TRACK_WIDTH = 960    # frames are matched at this width: fast, and still sharp enough
TRACK_SCALES = [0.55, 0.65, 0.75, 0.87, 1.0, 1.15, 1.32, 1.52, 1.75]  # the camera moves closer or further
TRACK_ANGLES = [-12, 0, 12]  # and tilts
TRACK_PAD = 0.15     # extra margin around a matched box, so a slightly-off match still holds the knob

DESCRIBE_PROMPT = """These are frames from a home cooking video, each labelled with its time in seconds.
For each frame, look at the stove, the pan and her hands. Answer with a JSON array only, one object per frame:
{"t": <seconds>, "heat": "off" | "low" | "medium" | "high" | "unknown", "heat_from": "flame" | "knob" | "display" | "none",
 "pan": "<what is in the pan and how it looks, under 15 words>",
 "adding": "<if something is going into the pan in this frame: what it looks like, e.g. 'yellow powder', 'white grains', 'chopped green leaves', 'pale liquid'; else empty>",
 "add_how": "<if adding: how, e.g. 'pinch from fingers', 'one spoon', 'poured from a small bowl', 'handful'; else empty>",
 "evidence": "<what you saw that shows the heat, under 12 words>"}
Judge heat from the flame size and colour, or a knob, dial or induction display if one shows. Use heat_from "flame"
only when you can actually see the flame in this frame; a pan sitting on the burner is not a flame reading. Use "unknown" when none
of these can be seen, or a hand covers the knob. Knobs differ between stoves: if you have no description of this one
and cannot tell its marks, use "unknown" rather than guess. A stove is not "off" while food in the pan is frying,
being stirred or having things added: if the knob seems to say off then, use "unknown". Describe added things by how they look; do not name an ingredient
you cannot be sure of. Do not guess."""

KNOB_PROMPT = """
The flame may be hidden, but the stove knob is visible. The person who filmed it says the knob works like this:
{knob}
After each frame comes a close-up of that knob. Read its position against this description and set heat_from "knob".
The camera may move, and the close-up is then found automatically: if it shows something other than that knob
(a pan, tiles, the other knob), judge the knob from the full frame if you can, else use "unknown".
If the close-up is blurred or a hand is on the knob, use "unknown"."""


def describe_prompt(knob: str | None = None, with_crops: bool = False) -> str:
    text = DESCRIBE_PROMPT
    if knob or with_crops:
        text += KNOB_PROMPT.format(knob=knob or "(no description given: read the marks on the knob if any)")
    return text


def sharpness(gray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def parse_box(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    try:
        x, y, w, h = (int(round(float(v))) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"--knob-box needs four numbers X,Y,W,H, got {text!r}")
    if w <= 0 or h <= 0:
        raise SystemExit("--knob-box width and height must be above 0")
    return x, y, w, h


def crop_box(frame, box):
    """The knob region from a full-size frame, clipped to the picture and scaled up for the model."""
    import cv2
    x, y, w, h = box
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame[y0:y1, x0:x1]
    if crop.shape[1] < KNOB_CROP_MIN or crop.shape[1] > KNOB_CROP_MAX:
        target = KNOB_CROP_MIN if crop.shape[1] < KNOB_CROP_MIN else KNOB_CROP_MAX
        scale = target / crop.shape[1]
        crop = cv2.resize(crop, (target, max(1, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_AREA
                          if scale < 1 else cv2.INTER_CUBIC)
    return crop


def frame_at(video: str, seconds: float):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Can't open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Couldn't read the frame at {seconds}s of {video}")
    return img


class KnobTracker:
    """Find the box marked at one moment in other frames of a hand-held video.

    Multi-scale, slightly rotated template matching on grey frames. The match score can't
    tell a right match from a wrong one reliably, so every match is kept: the image model
    is told the close-up was found automatically and may show something else.
    """

    def __init__(self, reference_frame, box):
        import cv2
        x, y, w, h = box
        self.f = TRACK_WIDTH / reference_frame.shape[1]
        crop = reference_frame[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            raise SystemExit("--knob-box is outside the frame")
        small = cv2.resize(crop, None, fx=self.f, fy=self.f, interpolation=cv2.INTER_AREA)
        self.template = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.box_w, self.box_h = crop.shape[1], crop.shape[0]

    @staticmethod
    def _rotate(img, angle):
        import cv2
        if angle == 0:
            return img
        h, w = img.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def find(self, frame) -> tuple[tuple[int, int, int, int], float]:
        """(x, y, w, h) in the frame's own pixels, padded, and the match score (0..1)."""
        import cv2
        f = TRACK_WIDTH / frame.shape[1]
        grey = cv2.cvtColor(cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        best = (-2.0, (0, 0), 1.0)
        for s in TRACK_SCALES:
            t = cv2.resize(self.template, None, fx=s * f / self.f, fy=s * f / self.f)
            if t.shape[0] < 8 or t.shape[1] < 8 or t.shape[0] >= grey.shape[0] or t.shape[1] >= grey.shape[1]:
                continue
            for a in TRACK_ANGLES:
                result = cv2.matchTemplate(grey, self._rotate(t, a), cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(result)
                if score > best[0]:
                    best = (score, loc, s)
        score, (lx, ly), s = best
        w, h = self.box_w * s, self.box_h * s
        x, y = lx / f, ly / f
        return (int(x - w * TRACK_PAD), int(y - h * TRACK_PAD),
                int(w * (1 + 2 * TRACK_PAD)), int(h * (1 + 2 * TRACK_PAD))), round(float(score), 3)


def pick_frames(video: str, frames_dir: Path, every: float, min_sharp: float, width: int = 768,
                knob_box=None, tracker: KnobTracker | None = None) -> list[dict]:
    """The sharpest frame in each window of `every` seconds, skipping windows where all are blurred.
    With knob_box, also saves a close-up of the knob from the full-size frame."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Can't open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_dir.mkdir(parents=True, exist_ok=True)
    picked, best, window, idx = [], None, 0, 0

    def flush(b):
        if b and b[0] >= min_sharp:
            score, t, frame = b
            stem = f"t_{int(round(t * 10)):06d}"  # tenths of a second, so short --every values never collide
            entry = {"t": round(t, 1), "file": f"frames/{stem}.jpg", "sharpness": round(score, 1)}
            if knob_box:
                box = knob_box
                if tracker is not None:  # the camera moves: find the knob again in this frame
                    box, entry["knob_match"] = tracker.find(frame)
                crop = crop_box(frame, box)
                if crop is not None:
                    cv2.imwrite(str(frames_dir / f"{stem}_knob.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    entry["knob_file"] = f"frames/{stem}_knob.jpg"
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(h * width / w)))
            cv2.imwrite(str(frames_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            picked.append(entry)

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


# ---------- finding the knob automatically ----------

# Qwen3-VL boxed the knob correctly and said "not found" when a plate hid it; Nova 2 Lite boxed burners instead.
LOCATE_MODEL = os.environ.get("ANDAAZ_LOCATE_MODEL") or "qwen.qwen3-vl-235b-a22b"
LOCATE_PROMPT = """This is a frame from a home cooking video. Find the control knob of the gas burner that the
food is cooking on. {knob}
Reply with JSON only: {{"found": true or false, "box": [x1, y1, x2, y2]}} where the box tightly encloses that one knob,
in coordinates from 0 to 1000 relative to the image width and height. If the knob is hidden or out of the picture,
reply {{"found": false}}."""
LOCATE_PAD = 0.6         # the close-up shows the knob with some stove around it, so the pointer reads against it
LOCATE_MAX_AREA = 0.06   # a "knob" box bigger than this share of the frame is a burner or a pan: rejected


def parse_knob_box(text: str, width: int, height: int) -> tuple[int, int, int, int] | None:
    """The model's 0-1000 box as padded pixels (x, y, w, h), or None if not found or not plausible."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        x1, y1, x2, y2 = [float(v) for v in data.get("box") or []]
    except (ValueError, TypeError):
        return None
    if data.get("found") is False or x2 <= x1 or y2 <= y1:
        return None
    if (x2 - x1) * (y2 - y1) / 1e6 > LOCATE_MAX_AREA:
        return None
    w, h = (x2 - x1) * width / 1000, (y2 - y1) * height / 1000
    x, y = x1 * width / 1000 - w * LOCATE_PAD, y1 * height / 1000 - h * LOCATE_PAD
    return int(x), int(y), int(w * (1 + 2 * LOCATE_PAD)), int(h * (1 + 2 * LOCATE_PAD))


def locate_knob(client, model_id: str, frame, knob: str | None) -> tuple[int, int, int, int] | None:
    import cv2
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    hint = f"The person who filmed it says: {knob}" if knob else ""
    resp = client.converse(modelId=model_id, messages=[{"role": "user", "content": [
        {"image": {"format": "jpeg", "source": {"bytes": jpg.tobytes()}}},
        {"text": LOCATE_PROMPT.format(knob=hint)}]}], inferenceConfig={"temperature": 0.0, "maxTokens": 200})
    text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
    return parse_knob_box(text, frame.shape[1], frame.shape[0])


def auto_knob_crops(video: str, frames: list[dict], out_dir: Path, client, model_id: str, knob: str | None,
                    workers: int = 8) -> int:
    """Find the knob in every frame (the camera moves, she changes burners, hands cover it) and save a close-up
    where it is found. Frames without one are read from the full picture, usually as unknown."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    def one(f):
        try:
            frame = frame_at(video, f["t"])
            box = locate_knob(client, model_id, frame, knob)
        except Exception as e:  # one bad call shouldn't lose the rest
            print(f"  knob at {f['t']}s: {str(e)[:100]}")
            return False
        crop = crop_box(frame, box) if box else None
        if crop is None:
            return False
        name = Path(f["file"]).stem + "_knob.jpg"
        cv2.imwrite(str(out_dir / "frames" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        f["knob_file"], f["knob_box"] = f"frames/{name}", list(box)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = sum(pool.map(one, frames))
    print(f"Found the knob in {found} of {len(frames)} frames ({model_id})")
    return found


def find_knob(video: str, out_dir: Path, at: float | None = None) -> Path:
    """Save one full-size frame with a labelled pixel grid, to read the knob's X,Y,W,H from."""
    import cv2
    if at is None:  # the middle of the video
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError(f"Can't open {video}")
        at = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30.0) / 2
        cap.release()
    img = frame_at(video, at)  # the same seek --knob-at uses, so the box matches this frame
    cv2.putText(img, f"--at {at:g}", (img.shape[1] - 200, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)
    h, w = img.shape[:2]
    for x in range(0, w, 50):
        cv2.line(img, (x, 0), (x, h), (0, 255, 255) if x % 100 == 0 else (0, 140, 140), 1)
        if x % 100 == 0:
            cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for y in range(0, h, 50):
        cv2.line(img, (0, y), (w, y), (0, 255, 255) if y % 100 == 0 else (0, 140, 140), 1)
        if y % 100 == 0 and y:
            cv2.putText(img, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "knob_finder.jpg"
    cv2.imwrite(str(path), img)
    return path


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
    heat = heat if heat in HEATS else "unknown"
    heat_from = str(note.get("heat_from", "")).lower().strip()
    heat_from = heat_from if heat_from in HEAT_FROM else ("none" if heat == "unknown" else "flame")
    adding = str(note.get("adding") or "").strip()
    if adding.lower() in ("none", "nothing", "no", "n/a", "-"):
        adding = ""
    return {"t": to_seconds(note.get("t"), 0.0), "heat": heat, "heat_from": heat_from,
            "pan": str(note.get("pan") or "")[:120], "adding": adding[:80],
            "add_how": str(note.get("add_how") or "")[:80] if adding else "",
            "evidence": str(note.get("evidence") or "")[:120]}


def blank_note(t: float) -> dict:
    return {"t": t, "heat": "unknown", "heat_from": "none", "pan": "", "adding": "", "add_how": "", "evidence": ""}


def image_block(path: Path) -> dict:
    return {"image": {"format": "jpeg", "source": {"bytes": path.read_bytes()}}}


def describe(frames: list[dict], out_dir: Path, client, model_id: str, batch: int = 8,
             knob: str | None = None) -> list[dict]:
    with_crops = any("knob_file" in f for f in frames)
    if with_crops:
        batch = max(1, min(batch, 5))  # two pictures per frame; keep each request small
    prompt = describe_prompt(knob, with_crops)
    notes = []
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        content = [{"text": prompt}]
        for f in chunk:
            content.append({"text": f"Frame at {f['t']} seconds:"})
            content.append(image_block(out_dir / f["file"]))
            if f.get("knob_file"):
                content.append({"text": f"Knob close-up at {f['t']} seconds:"})
                content.append(image_block(out_dir / f["knob_file"]))
        resp = client.converse(modelId=model_id, messages=[{"role": "user", "content": content}],
                               inferenceConfig={"temperature": 0.0, "maxTokens": 2000})
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        got = {round(to_seconds(n.get("t")), 1): clean(n) for n in parse_json_array(text)}
        for f in chunk:  # one note per frame we sent, even if the model skipped one
            notes.append(got.get(f["t"], blank_note(f["t"])))
    return notes


OFF_WHILE_COOKING_S = 10.0  # an "off" this close to something going into the pan is a misread knob


def no_off_while_cooking(notes: list[dict]) -> list[dict]:
    """An image model that doesn't know a stove's knob often reads it as off mid-cooking. A stove isn't off while
    things are going into the pan, so such a reading becomes unknown (a real off, like letting a filling cool,
    has nothing added around it)."""
    adds = [n["t"] for n in notes if n.get("adding")]
    for n in notes:
        if n.get("heat") == "off" and n.get("heat_from") != "flame" and any(
                abs(n["t"] - t) <= OFF_WHILE_COOKING_S for t in adds):
            n["heat"], n["evidence"] = "unknown", f"read as off while cooking ({n.get('evidence', '')})".strip()
    return notes


def heat_periods(notes: list[dict]) -> list[dict]:
    """Turn spot readings into settings: each reading holds until a different one.

    Unknown readings (hand on the knob, flame out of view) don't end a setting. A single
    reading that disagrees with the readings on both sides, which agree with each other and are
    within SHAKE_WINDOW_S of it, is treated as camera shake and dropped. Readings further apart,
    like hand-filled change points, are always kept: a minute of OFF between two mediums is real.
    """
    known = sorted((n for n in notes if n.get("heat") in KNOWN_HEATS), key=lambda n: float(n["t"]))

    def shake(i: int) -> bool:
        if not 0 < i < len(known) - 1:
            return False
        before, n, after = known[i - 1], known[i], known[i + 1]
        return (before["heat"] == after["heat"] != n["heat"]
                and float(n["t"]) - float(before["t"]) <= SHAKE_WINDOW_S
                and float(after["t"]) - float(n["t"]) <= SHAKE_WINDOW_S)

    kept = [n for i, n in enumerate(known) if not shake(i)]
    if not kept:
        return []
    last_t = max(float(n["t"]) for n in notes)
    periods: list[dict] = []
    for n in kept:
        t = float(n["t"])
        if periods and periods[-1]["heat"] == n["heat"]:
            periods[-1]["readings"] += 1
            continue
        if periods:
            periods[-1]["end"] = t
        periods.append({"start": t, "end": None, "heat": n["heat"],
                        "from": n.get("heat_from") or "video", "readings": 1})
    periods[-1]["end"] = last_t
    return periods


class OllamaVision:
    """A local vision model behind Ollama, answering in the same shape as Bedrock's converse()."""

    def __init__(self, host: str = "http://localhost:11434", post=None):
        self.host = host.rstrip("/")
        self.post = post or self._post

    def _post(self, url: str, payload: dict) -> dict:
        import urllib.request
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def converse(self, modelId, messages, inferenceConfig=None):
        text, images = [], []
        for part in messages[0]["content"]:
            if "text" in part:
                text.append(part["text"])
            elif "image" in part:
                images.append(base64.b64encode(part["image"]["source"]["bytes"]).decode("ascii"))
                text.append(f"(image {len(images)})")
        payload = {"model": modelId, "stream": False,
                   "options": {"temperature": (inferenceConfig or {}).get("temperature", 0.0)},
                   "messages": [{"role": "user", "content": "\n".join(text), "images": images}]}
        reply = self.post(f"{self.host}/api/chat", payload)
        return {"output": {"message": {"content": [{"text": reply.get("message", {}).get("content", "")}]}}}


class GeminiVision:
    """Google Gemini answering in the same shape as Bedrock's converse(). Waits and retries when the free tier
    says too many requests."""

    def __init__(self, client=None, retries: int = 4, sleep=None, fallbacks=None):
        if client is None:
            from google import genai
            client = genai.Client()  # key from GEMINI_API_KEY
        self.client, self.retries = client, retries
        self.fallbacks = list(GEMINI_VISION_FALLBACKS if fallbacks is None else fallbacks)
        self.current = None  # the model that answered last, once the first one was busy
        import time
        self.sleep = sleep or time.sleep

    def converse(self, modelId, messages, inferenceConfig=None):
        from google.genai import types
        parts = []
        for part in messages[0]["content"]:
            if "text" in part:
                parts.append(types.Part.from_text(text=part["text"]))
            elif "image" in part:
                parts.append(types.Part.from_bytes(data=part["image"]["source"]["bytes"], mime_type="image/jpeg"))
        config = types.GenerateContentConfig(temperature=(inferenceConfig or {}).get("temperature", 0.0))
        first = self.current or modelId
        models = [first] + [m for m in [modelId, *self.fallbacks] if m != first]
        for n, model in enumerate(models):
            for attempt in range(self.retries + 1):
                try:
                    reply = self.client.models.generate_content(model=model, contents=parts, config=config)
                    self.current = model  # stay on the model that answered
                    return {"output": {"message": {"content": [{"text": reply.text or ""}]}}}
                except Exception as e:  # rate limit or a busy server: wait and try again, then another model
                    busy = getattr(e, "code", None) in (429, 500, 503) or "RESOURCE_EXHAUSTED" in str(e)
                    if not busy:
                        raise
                    if attempt == self.retries:
                        if n + 1 == len(models):
                            raise
                        break
                    self.sleep(min(60, 5 * 2 ** attempt))


def run(args: argparse.Namespace, client=None) -> Path:
    out_dir = Path(args.out)
    if getattr(args, "find_knob", False):
        path = find_knob(args.video, out_dir, getattr(args, "at", None))
        print(f"Open {path}, find the knob, and pass its box as --knob-box X,Y,W,H (pixels, from the grid)")
        return path
    knob_box = parse_box(getattr(args, "knob_box", None))
    knob = getattr(args, "knob", None)
    knob_at = getattr(args, "knob_at", None)
    tracker = None
    if knob_box and knob_at is not None:
        tracker = KnobTracker(frame_at(args.video, knob_at), knob_box)
        print(f"Following the knob box from {knob_at}s through the video")
    frames = pick_frames(args.video, out_dir / "frames", args.every, args.min_sharp, knob_box=knob_box,
                         tracker=tracker)
    print(f"Kept {len(frames)} sharp frames in {out_dir / 'frames'}")
    visual = out_dir / "visual.json"
    if args.describe:
        provider = getattr(args, "provider", "bedrock")
        model = args.model
        if client is None:
            if provider == "ollama":
                client = OllamaVision(getattr(args, "ollama_host", "http://localhost:11434"))
                model = DEFAULT_OLLAMA_VISION if model == DEFAULT_MODEL else model
            elif provider == "gemini":
                client = GeminiVision()
                model = DEFAULT_GEMINI_VISION if model == DEFAULT_MODEL else model
            else:
                import boto3
                from botocore.config import Config
                client = boto3.Session(region_name=args.region).client(
                    "bedrock-runtime", config=Config(max_pool_connections=16, read_timeout=300))
        if getattr(args, "auto_knob", False) and not knob_box:
            locate = LOCATE_MODEL if provider == "bedrock" else model
            auto_knob_crops(args.video, frames, out_dir, client, locate, knob)
        (out_dir / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
        notes = describe(frames, out_dir, client, model, knob=knob)
        if not knob:  # with the knob described, trust the readings
            notes = no_off_while_cooking(notes)
        data = {"source": provider if provider in ("ollama", "gemini") else "bedrock", "notes": notes}
        if knob:
            data["knob"] = knob
    elif visual.exists():
        (out_dir / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
        print(f"{visual} already exists; left it as it is.")
        return visual
    else:
        (out_dir / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
        data = {"source": "you",
                "how": "Fill heat (off, low, medium, high) only where it changes: each value holds until the "
                       "next one. Set heat_from to flame, knob or display. When she adds something without "
                       "naming it, write what it looks like in adding and how in add_how (pinch, one spoon, "
                       "poured from a bowl). Leave the rest blank.",
                "notes": [{"t": f["t"], "frame": f["file"], **({"knob_frame": f["knob_file"]} if "knob_file" in f else {}),
                           "heat": None, "heat_from": "", "pan": "", "adding": "", "add_how": ""} for f in frames]}
        if knob:
            data["knob"] = knob
    visual.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    seen = sum(1 for n in data["notes"] if n.get("heat") in KNOWN_HEATS)
    adds = sum(1 for n in data["notes"] if n.get("adding"))
    print(f"Wrote {visual} ({seen} heat readings, {adds} moments where something is being added)")
    return visual


def utf8_output() -> None:
    """Hindi text in output crashes on Windows when it is piped or logged (cp1252); write UTF-8 instead."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> None:
    utf8_output()
    from make_recipe import load_env  # API keys from .env
    load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True, help="the clip's output folder, e.g. out/my_recording")
    p.add_argument("--every", type=float, default=3.0,
                   help="one frame per this many seconds (default 3; adding something takes a few seconds)")
    p.add_argument("--min-sharp", type=float, default=40.0, help="skip frames blurrier than this (default 40)")
    p.add_argument("--describe", action="store_true", help="ask an image model to read the frames")
    p.add_argument("--provider", choices=["bedrock", "gemini", "ollama"], default="bedrock",
                   help="bedrock (default, needs AWS) or ollama (local vision model)")
    p.add_argument("--ollama-host", default="http://localhost:11434")
    p.add_argument("--region", default=None)
    p.add_argument("--auto-knob", action="store_true",
                   help=f"find the knob in every frame ({LOCATE_MODEL}) and read it from a close-up")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"model id (default {DEFAULT_MODEL}; with --provider ollama, {DEFAULT_OLLAMA_VISION})")
    p.add_argument("--knob", default=None, help='how the knob works, e.g. "off = up; high = quarter turn left; low = down"')
    p.add_argument("--knob-box", default=None, help="X,Y,W,H of the knob in video pixels (find it with --find-knob)")
    p.add_argument("--knob-at", type=float, default=None,
                   help="hand-held camera: the second --knob-box was read at; the box is then followed through the video")
    p.add_argument("--find-knob", action="store_true", help="only write knob_finder.jpg, a frame with a pixel grid")
    p.add_argument("--at", type=float, default=None, help="with --find-knob: the second to take the frame from")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
