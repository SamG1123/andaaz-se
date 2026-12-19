#!/usr/bin/env python3
"""Day 2: line up her words with her hands.

Reads words.json (from transcribe_clip.py) and hands.jsonl (from hand_landmarks.py)
in one output folder, finds the vague amount words ("इतना सा", "थोड़ा", "चुटकी"...),
looks at her hands around each one, and guesses the amount.

If visual.json (from watch_stove.py) is in the folder, the moments where something is being
added without her naming it are matched with her hands too, so the recipe can say "a yellow
powder, about a pinch (from her hands)". Run watch_stove.py first for this.

Output: aligned.json in the same folder, and with --video a cue_<n>.jpg still for each cue
and an add_<n>.jpg still for each unnamed addition.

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
    # how Whisper often writes थोड़ा: without the aspiration (तोड़ा also means "broke", but in a
    # cooking video it is nearly always "a little")
    "तोड़ा", "तोड़ी", "तोड़े", "तोडा", "तोडी", "तोडे",
}
# An exact amount said right after a vague word ("थोड़ा सा आधा चम्मच") beats any hand reading:
# in real videos her hands are often holding the spoon or jar, not showing a size.
MEASURE_WORDS = {
    "चम्मच", "चमच", "चम्च", "सम्मच", "कटोरी", "कटोरा", "चुटकी", "ग्राम", "कप", "गिलास", "मुट्ठी",
    "spoon", "spoons", "chammach", "katori", "chutki", "cup", "cups", "gram", "grams", "tsp", "tbsp",
}
QUANTITY_WORDS = {
    "एक", "दो", "तीन", "चार", "पांच", "आधा", "आधी", "आदा", "आदी", "डेढ़", "डेढ", "देड", "डेड", "ढाई", "पाव", "सवा",
    "ek", "do", "teen", "aadha", "adha", "dedh", "half", "one", "two",
}
SAID_AMOUNT_WORDS = 4           # look this many words past the vague word for an exact amount
SAID_AMOUNT_S = 2.5             # ...said within this many seconds of it
SENTENCE_END = set("।.?!|")
BEFORE_S, AFTER_S = 0.4, 1.2   # look at hands from just before the word to a bit after it
SEGMENT_GAP_S = 1.2            # a pause this long starts a new step
ADD_WINDOW_S = 1.5             # hands this far either side of a frame where something goes into the pan
ADD_NEAR_CUE_S = 2.0           # an addition this close to a spoken amount word belongs to that cue
ADD_MERGE_S = 4.0              # additions closer than this are one pour seen in two frames
WORDS_BEFORE_S, WORDS_AFTER_S = 4.0, 2.0   # her words around an unnamed addition ("ye daalo")


def norm(word: str) -> str:
    """Lowercase, drop the nukta dot and any punctuation; keep letters and Devanagari vowel signs."""
    # NFD splits one-character letters like ड़ (U+095C) into ड + nukta, so both spellings match
    word = unicodedata.normalize("NFD", word).lower().replace("\u093c", "")
    return "".join(c for c in word if unicodedata.category(c)[0] in "LMN")


CUE_NORM = {norm(w) for w in CUE_WORDS}


def is_cue(word: str) -> bool:
    return norm(word) in CUE_NORM


MEASURE_NORM = {norm(w) for w in MEASURE_WORDS}
QUANTITY_NORM = {norm(w) for w in QUANTITY_WORDS}


def is_quantity(word: str) -> bool:
    n = norm(word)
    return n in QUANTITY_NORM or (bool(n) and n.isdigit())


def said_amount(words: list[dict], i: int, j: int) -> tuple[str, int] | None:
    """An exact amount she says with the vague phrase words[i..j]: ("आधा चम्मच", index of its last word).

    Either the vague word is itself a measure with a number before it ("एक चुटकी"), or a
    number + measure follows within a few words ("थोड़ा सा आधा चम्मच").
    """
    if norm(words[i]["word"]) in MEASURE_NORM and i > 0 and is_quantity(words[i - 1]["word"]):
        return f"{words[i - 1]['word']} {words[i]['word']}", j
    q = None
    for k in range(j + 1, min(len(words), j + 1 + SAID_AMOUNT_WORDS)):
        if words[k]["start"] - words[j]["end"] > SAID_AMOUNT_S:
            break
        if is_quantity(words[k]["word"]):
            q = k if q is None else q
        elif norm(words[k]["word"]) in MEASURE_NORM and q is not None:
            text = " ".join(w["word"] for w in words[q:k + 1])
            return "".join(c for c in text if c not in ",।.?!|").strip(), k
        elif q is not None:
            q = None  # a number not followed by a measure ("एक मिनट"): keep looking
    return None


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


def gesture_near(frames: list[dict], start: float, end: float, debug: bool = False,
                 adding: bool = False) -> dict:
    """The hand shape seen most around [start, end].

    adding=True is for a moment something is dropped into the pan: the hand opens as it lets go,
    so an open palm only counts if no amount-showing shape (pinch, fist...) was seen at all.
    """
    window = [f for f in frames if start - BEFORE_S <= f["t"] <= end + AFTER_S and f["hands"]]
    if not window:
        return {"gesture": "unknown", "frames_seen": 0, "agreement": 0.0}
    labels = []
    for f in window:
        shape, feats = classify_frame(f["hands"])
        labels.append((shape, f, feats))
    known = [l for l in labels if l[0] != "unknown"] or labels
    if adding:
        known = [l for l in known if l[0] != "open_palm"] or known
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


def silent_adds(notes: list[dict], frames: list[dict], words: list[dict], cues: list[dict],
                debug: bool = False) -> list[dict]:
    """Moments the camera saw something go into the pan. One next to a spoken amount word is
    attached to that cue (seen_adding); the rest become additions she never named."""
    adds: list[dict] = []
    for n in sorted((n for n in notes if str(n.get("adding") or "").strip()), key=lambda n: float(n["t"])):
        t, looks = float(n["t"]), str(n["adding"]).strip()
        how = str(n.get("add_how") or "").strip()
        cue = next((c for c in cues if c["start"] - ADD_NEAR_CUE_S <= t <= c["end"] + ADD_NEAR_CUE_S), None)
        if cue is not None:
            cue.setdefault("seen_adding", looks)
            if how:
                cue.setdefault("seen_how", how)
            continue
        if adds and t - adds[-1]["last_t"] < ADD_MERGE_S:
            adds[-1]["last_t"] = t  # the same pour, seen again
            continue
        g = gesture_near(frames, t - ADD_WINDOW_S, t + ADD_WINDOW_S, debug, adding=True)
        nearby = " ".join(w["word"] for w in words if t - WORDS_BEFORE_S <= w["start"] <= t + WORDS_AFTER_S)
        adds.append({"t": t, "last_t": t, "looks_like": looks, "how": how, "words_nearby": nearby,
                     **g, "amount_guess": amount_for(g["gesture"])["amount"]})
    for a in adds:
        a.pop("last_t")
    return adds


def align(words: list[dict], frames: list[dict], debug: bool = False, visual: dict | None = None) -> dict:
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
            cue = {"phrase": phrase, "start": w["start"], "end": words[j]["end"], "word_ids": list(range(i, j + 1)),
                   **g, "amount_guess": amount_for(g["gesture"])["amount"]}
            said = said_amount(words, i, j)
            if said:
                cue["said_amount"], cue["amount_guess"] = said[0], f"{said[0]} (she says)"
                j = max(j, said[1])  # "थोड़ा सा एक चुटकी" is one cue, not two
            cues.append(cue)
            i = j + 1
        else:
            i += 1
    segs = segments(words)
    for s in segs:
        s["cues"] = [n for n, c in enumerate(cues) if c["word_ids"][0] in s["word_ids"]]
    adds = silent_adds((visual or {}).get("notes", []), frames, words, cues, debug)
    for w in words:
        w.pop("_i", None)
    with_hands = sum(1 for f in frames if f["hands"])
    return {"segments": segs, "cues": cues, "adds": adds,
            "stats": {"words": len(words), "frames": len(frames), "frames_with_hands": with_hands,
                      "cues": len(cues), "unnamed_adds": len(adds)}}


def run(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    words, frames = load(out_dir)
    vpath = out_dir / "visual.json"
    visual = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else None
    result = align(words, frames, debug=args.debug, visual=visual)
    if args.video:
        for old in [*out_dir.glob("cue_*.jpg"), *out_dir.glob("add_*.jpg")]:  # stills from an earlier run
            old.unlink()
        for prefix, items in (("cue", result["cues"]), ("add", result["adds"])):
            for n, c in enumerate(items):
                if "frame" in c:
                    still = out_dir / f"{prefix}_{n}.jpg"
                    if save_still(Path(args.video), c["frame"], still):
                        c["still"] = still.name
    (out_dir / "aligned.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['stats']['cues']} amount cues in {len(result['segments'])} spoken steps -> {out_dir / 'aligned.json'}")
    for c in result["cues"]:
        extra = f"  {c.get('features')}" if args.debug else ""
        print(f"  {c['start']:7.2f}s  {c['phrase']:<14} -> {c['gesture']:<12} {c['amount_guess']}"
              f"  (agree {c['agreement']}, {c['frames_seen']} frames){extra}")
    if result["adds"]:
        print(f"{len(result['adds'])} things added without being named:")
    for a in result["adds"]:
        print(f"  {a['t']:7.2f}s  {a['looks_like']:<20} -> {a['gesture']:<12} {a['amount_guess']}")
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
    p.add_argument("out_dir", help="folder with words.json and hands.jsonl, e.g. out/test_clip")
    p.add_argument("--video", help="the clip, to save a still of each gesture (good for the demo)")
    p.add_argument("--debug", action="store_true", help="print hand measurements for each cue, to tune gestures.py")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
