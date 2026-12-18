"""Hand shape -> rough cooking amount.

Uses MediaPipe's world landmarks (metres, centred on the hand), so the numbers
don't change with how far the hand is from the camera.

The thresholds are first guesses. Calibrate them on your own recording:
  python scripts/align.py out/<clip> --debug
prints the measured features for every cue, so you can see where a real pinch
or cupped palm lands and move the numbers below.
"""
from __future__ import annotations

import math

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9
FINGERS = [(5, 8), (9, 12), (13, 16), (17, 20)]  # (knuckle, tip) for index, middle, ring, pinky

# Tune these on your own clips.
PINCH_MAX = 0.35        # thumb-index gap / hand size below this = touching
CURLED_MAX = 1.25       # tip-to-wrist / knuckle-to-wrist below this = finger folded
EXTENDED_MIN = 1.65     # above this = finger straight
TWO_HANDS_APART = 0.25  # wrist gap as a share of the frame width
OPEN_SHAPES = {"open_palm", "cupped_palm"}  # hand shapes that can show a size between two hands

# What each shape usually means in a kitchen. Rough on purpose: the recipe says "about".
AMOUNTS = {
    "pinch": {"hindi": "चुटकी भर", "amount": "a pinch (about 1/8 tsp)"},
    "small_gap": {"hindi": "थोड़ा सा", "amount": "a little (about 1/2 to 1 tsp)"},
    "cupped_palm": {"hindi": "हथेली भर", "amount": "a small palmful (about 2 to 3 tbsp)"},
    "fist": {"hindi": "मुट्ठी भर", "amount": "a handful (about 1/4 to 1/2 cup)"},
    "two_hands": {"hindi": "इतना", "amount": "a size shown with both hands"},
    "open_palm": {"hindi": "", "amount": "no amount (showing or stopping)"},
    "unknown": {"hindi": "", "amount": "unclear from the video"},
}


def _dist(a, b) -> float:
    return math.dist(a[:3], b[:3])


def features(world: list[list[float]]) -> dict:
    """Size-free measurements of one hand from its 21 world points."""
    size = _dist(world[WRIST], world[MIDDLE_MCP]) or 1e-6
    ext = []
    for knuckle, tip in FINGERS:
        base = _dist(world[WRIST], world[knuckle]) or 1e-6
        ext.append(_dist(world[WRIST], world[tip]) / base)
    gap = _dist(world[THUMB_TIP], world[INDEX_TIP])
    return {
        "pinch_ratio": round(gap / size, 3),
        "gap_cm": round(gap * 100, 1),
        "extension": [round(e, 3) for e in ext],
    }


def classify_hand(world: list[list[float]]) -> tuple[str, dict]:
    if not world or len(world) < 21:
        return "unknown", {}
    f = features(world)
    ext = f["extension"]
    curled = sum(e < CURLED_MAX for e in ext)
    straight = sum(e > EXTENDED_MIN for e in ext)
    if f["pinch_ratio"] < PINCH_MAX:
        shape = "pinch"
    elif curled == 4:
        shape = "fist"
    elif straight == 4:
        shape = "open_palm"
    elif ext[0] > EXTENDED_MIN and curled >= 2 and f["gap_cm"] < 6:
        shape = "small_gap"  # thumb and index held a little apart, "itna sa"
    elif curled <= 1 and straight <= 2:
        shape = "cupped_palm"  # fingers half bent, together
    else:
        shape = "unknown"
    return shape, f


def classify_frame(hands: list[dict]) -> tuple[str, dict]:
    """One label for a frame: both hands open and apart = a size; else the most confident hand.

    While cooking, one hand often stirs and the other holds the pan, so two hands apart is
    not enough: both must be open (not gripping a spoon or handle) to count as showing a size.
    """
    if not hands:
        return "unknown", {}
    if len(hands) >= 2:
        a, b = hands[0]["landmarks"][0], hands[1]["landmarks"][0]  # wrists, image coordinates
        apart = math.dist(a[:2], b[:2])
        if apart > TWO_HANDS_APART:
            shapes = [classify_hand(h.get("world") or [])[0] for h in hands[:2]]
            if all(s in OPEN_SHAPES for s in shapes):
                return "two_hands", {"wrists_apart": round(apart, 3), "shapes": shapes}
    best = max(hands, key=lambda h: h.get("score") or 0)
    return classify_hand(best.get("world") or [])


def amount_for(shape: str) -> dict:
    return AMOUNTS.get(shape, AMOUNTS["unknown"])
