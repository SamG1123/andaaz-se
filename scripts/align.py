#!/usr/bin/env python3
"""Day 2: line up her words with her hands.

Reads words.json (from transcribe_clip.py) and hands.jsonl (from hand_landmarks.py)
in one output folder, finds the vague amount words ("इतना सा", "थोड़ा", "चुटकी"...),
looks at her hands around each one, and guesses the amount.

Output: aligned.json in the same folder, and with --video a cue_<n>.jpg still for each cue.

Example:
  python scripts/align.py out/test_clip --video data/test_clip.mp4
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from gestures import amount_for, classify_frame

# Words that mean "an amount I'm not saying out loud". Compared after removing the nukta dot.
CUE_WORDS = {
    "इतना", "इतनी", "इतने", "थोड़ा", "थोड़ी", "थोड़े", "थोडा", "थोडी", "थोडे", "जरा", "ज़रा",
    "चुटकी", "मुट्ठी", "मुठ्ठी", "अंदाज", "अंदाज़", "अंदाजे", "अंदाज़े", "अंदाज़न", "हिसाब",
    "itna", "itni", "thoda", "thodi", "chutki", "mutthi", "andaaz", "andaz",
}
SENTENCE_END = set("।.?!|")
BEFORE_S, AFTER_S = 0.4, 1.2   # look at hands from just before the word to a bit after it
SEGMENT_GAP_S = 1.2            # a pause this long starts a new step


def norm(word: str) -> str:
    """Lowercase, drop the nukta dot and any punctuation; keep letters and Devanagari vowel signs."""
    # NFD splits one-character letters like ड़ (U+095C) into ड + nukta, so both spellings match
    word = unicodedata.normalize("NFD", word).lower().replace("\u093c", "")
    return "".join(c for c in word if unicodedata.category(c)[0] in "LMN")


CUE_NORM = {norm(w) for w in CUE_WORDS}


def is_cue(word: str) -> bool:
    return norm(word) in CUE_NORM


def load(out_dir: Path) -> tuple[list[dict], list[dict]]:
    words = json.loads((out_dir / "words.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (out_dir / "hands.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return words, frames


def segments(words: list[dict]) -> list[dict]:
    """Group words into spoken sentences: split on । . ? ! or a long pause."""
    segs, cur = [], []
    for i, w in enumerate(words):
        if cur and w["start"] - cur[-1]["end"] > SEGMENT_GAP_S:
            segs.append(cur)
            cur = []
        cur.append(w)
        if any(c in SENTENCE_END for c in w.get("punct", "")) or i == len(words) - 1:
            segs.append(cur)
            cur = []
    out = []
    for ws in segs:
        if ws:
            text = " ".join(w["word"] + w.get("punct", "") for w in ws)
            out.append({"start": ws[0]["start"], "end": ws[-1]["end"], "text": text, "word_ids": [w["_i"] for w in ws]})
    return out


def gesture_near(frames: list[dict], start: float, end: float, debug: bool = False) -> dict:
    window = [f for f in frames if start - BEFORE_S <= f["t"] <= end + AFTER_S and f["hands"]]
    if not window:
        return {"gesture": "unknown", "frames_seen": 0, "agreement": 0.0}
    labels = []
    for f in window:
        shape, feats = classify_frame(f["hands"])
        labels.append((shape, f, feats))
    known = [l for l in labels if l[0] != "unknown"] or labels
    votes = Counter(shape for shape, _, _ in known)
    shape, count = votes.most_common(1)[0]
    mid = (start + end) / 2
    _, frame, feats = min((l for l in known if l[0] == shape), key=lambda l: abs(l[1]["t"] - mid))
    result = {
        "gesture": shape,
        "frames_seen": len(window),
        "agreement": round(count / len(known), 2),
        "frame": frame["frame"],
        "t": frame["t"],
    }
    if debug:
        result["features"] = feats
        result["votes"] = dict(votes)
    return result


def save_still(video: Path, frame_no: int, path: Path) -> bool:
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, img = cap.read()
    cap.release()
    return bool(ok) and cv2.imwrite(str(path), img)


def align(words: list[dict], frames: list[dict], debug: bool = False) -> dict:
    for i, w in enumerate(words):
        w["_i"] = i
    cues = []
    i = 0
    while i < len(words):
        w = words[i]
        if is_cue(w["word"]):
            # take the phrase: the cue word plus a following "सा/सी/से/भर" ("इतना सा", "मुट्ठी भर")
            j = i
            while j + 1 < len(words) and norm(words[j + 1]["word"]) in {"सा", "सी", "से", "भर", "sa", "si", "bhar"} \
                    and words[j + 1]["start"] - words[j]["end"] < 0.6:
                j += 1
            phrase = " ".join(x["word"] for x in words[i:j + 1])
            g = gesture_near(frames, w["start"], words[j]["end"], debug)
            cues.append({
                "phrase": phrase, "start": w["start"], "end": words[j]["end"], "word_ids": list(range(i, j + 1)),
                **g, **{"amount_guess": amount_for(g["gesture"])["amount"]},
            })
            i = j + 1
        else:
            i += 1
    segs = segments(words)
    for s in segs:
        s["cues"] = [n for n, c in enumerate(cues) if c["word_ids"][0] in s["word_ids"]]
    for w in words:
        w.pop("_i", None)
    with_hands = sum(1 for f in frames if f["hands"])
    return {"segments": segs, "cues": cues,
            "stats": {"words": len(words), "frames": len(frames), "frames_with_hands": with_hands, "cues": len(cues)}}


def run(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    words, frames = load(out_dir)
    result = align(words, frames, debug=args.debug)
    if args.video:
        for n, c in enumerate(result["cues"]):
            if "frame" in c:
                still = out_dir / f"cue_{n}.jpg"
                if save_still(Path(args.video), c["frame"], still):
                    c["still"] = still.name
    (out_dir / "aligned.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['stats']['cues']} amount cues in {len(result['segments'])} spoken steps -> {out_dir / 'aligned.json'}")
    for c in result["cues"]:
        extra = f"  {c.get('features')}" if args.debug else ""
        print(f"  {c['start']:7.2f}s  {c['phrase']:<14} -> {c['gesture']:<12} {c['amount_guess']}"
              f"  (agree {c['agreement']}, {c['frames_seen']} frames){extra}")
    return out_dir


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", help="folder with words.json and hands.jsonl, e.g. out/test_clip")
    p.add_argument("--video", help="the clip, to save a still of each gesture (good for the demo)")
    p.add_argument("--debug", action="store_true", help="print hand measurements for each cue, to tune gestures.py")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
