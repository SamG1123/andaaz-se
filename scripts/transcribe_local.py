#!/usr/bin/env python3
"""Fallback for transcribe_clip.py: transcribe Hindi on your laptop with faster-whisper.

Use this only if Amazon Transcribe is unavailable (for example, the AWS account is on hold).
It writes the same files transcribe_clip.py does, so align.py and make_recipe.py work unchanged:
  words.json      one entry per spoken word: word, start, end (seconds), confidence
  transcript.txt  the plain Hindi transcript
  transcribe_source.txt  says which engine made the transcript (for the writeup)

Setup (once):  py -3.12 -m pip install faster-whisper
The first run downloads the model (about 1.5 GB for "medium"). "small" is faster but weaker on Hindi.

Example:
  python scripts/transcribe_local.py data/my_clip_steady.mp4 --out out/my_clip
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

SAMPLE_RATE = 16000  # what Whisper models expect


def load_audio(path: Path):
    """The clip's sound as 16 kHz mono float samples, decoded by ffmpeg.

    faster-whisper can decode files itself through PyAV, but some PyAV releases break it
    (open() got an unexpected keyword argument 'metadata_errors'); ffmpeg is needed anyway.
    """
    import numpy as np
    if shutil.which("ffmpeg") is None:
        return str(path)  # let faster-whisper try on its own
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def to_words(segments) -> tuple[list[dict], str]:
    """Flatten faster-whisper segments into the same word list transcribe_clip.py makes."""
    words: list[dict] = []
    texts: list[str] = []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in (seg.words or []):
            token = w.word.strip()
            if not token:
                continue
            words.append({"word": token, "start": round(float(w.start), 3),
                          "end": round(float(w.end), 3),
                          "confidence": round(float(getattr(w, "probability", 0.0)), 3)})
    return words, " ".join(t for t in texts if t)


def run(args: argparse.Namespace, model=None) -> Path:
    video = Path(args.video)
    out_dir = Path(args.out) if args.out else Path("out") / video.stem.removesuffix("_steady")
    out_dir.mkdir(parents=True, exist_ok=True)
    if model is None:
        from faster_whisper import WhisperModel
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
    language = getattr(args, "language", "hi") or "hi"
    segments, info = model.transcribe(load_audio(video), language=None if language == "auto" else language,
                                      word_timestamps=True, vad_filter=True, beam_size=5)
    if language == "auto":
        print(f"Detected language: {getattr(info, 'language', '?')}")
    words, text = to_words(segments)
    (out_dir / "words.json").write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "transcript.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "transcribe_source.txt").write_text(f"faster-whisper {args.model} (local fallback)\n", encoding="utf-8")
    print(f"{len(words)} words -> {out_dir / 'words.json'}")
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
    p.add_argument("video", help="the cooking clip (steadied or not; only the audio is used)")
    p.add_argument("--out", default=None, help="output folder (default out/<clip name>)")
    p.add_argument("--model", default="medium", help="faster-whisper model size: small, medium or large-v3")
    p.add_argument("--language", default="hi", help="spoken language code (hi, en, ...) or auto (default hi)")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
