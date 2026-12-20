#!/usr/bin/env python3
"""Upload a cooking clip to S3 and transcribe it with Amazon Transcribe (Hindi).

Output (in --out, default out/<clip name>/):
  transcribe_raw.json  the full Amazon Transcribe result
  words.json           one entry per spoken word: word, start, end (seconds), confidence
  transcript.txt       the plain Hindi transcript

Example:
  python scripts/transcribe_clip.py data/test_clip.mp4 --bucket my-andaaz-bucket
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MEDIA_FORMATS = {".flac": "flac", ".mp3": "mp3", ".mp4": "mp4", ".m4a": "m4a",
                 ".wav": "wav", ".ogg": "ogg", ".webm": "webm", ".amr": "amr"}


def extract_audio(video: Path, out_dir: Path) -> Path:
    """Pull a 16 kHz mono FLAC track out of the video. Smaller upload, same words."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install it, or pass --no-extract to upload the video as is.")
    out_dir.mkdir(parents=True, exist_ok=True)
    audio = out_dir / f"{video.stem}.flac"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
                    "-vn", "-ac", "1", "-ar", "16000", str(audio)], check=True)
    return audio


def parse_transcribe_json(data: dict) -> tuple[list[dict], str]:
    """Turn Amazon Transcribe output into a flat list of timed words.

    Punctuation items carry no time, so they are glued onto the word before them.
    """
    results = data["results"]
    words: list[dict] = []
    for item in results.get("items", []):
        alt = item["alternatives"][0]
        if item["type"] == "pronunciation":
            words.append({
                "word": alt["content"],
                "start": float(item["start_time"]),
                "end": float(item["end_time"]),
                "confidence": float(alt.get("confidence", 0.0)),
                **({"speaker": item["speaker_label"]} if "speaker_label" in item else {}),
            })
        elif item["type"] == "punctuation" and words:
            words[-1]["punct"] = words[-1].get("punct", "") + alt["content"]
    transcripts = results.get("transcripts") or [{"transcript": ""}]
    return words, transcripts[0]["transcript"]


SHORT_CODES = {"hi": "hi-IN", "en": "en-IN", "ta": "ta-IN", "te": "te-IN", "mr": "mr-IN", "bn": "bn-IN",
               "gu": "gu-IN", "kn": "kn-IN", "ml": "ml-IN", "pa": "pa-IN"}
AUTO_LANGUAGES = ["hi-IN", "en-IN", "en-US"]  # what Transcribe picks from with --language auto


def language_settings(language: str | None) -> dict:
    """Transcribe settings for a language: "hi" or "hi-IN" -> Hindi (India); "auto" -> let Transcribe detect it."""
    language = (language or "hi-IN").strip()
    if language == "auto":
        return {"IdentifyLanguage": True, "LanguageOptions": AUTO_LANGUAGES}
    return {"LanguageCode": SHORT_CODES.get(language, language)}


def run(args: argparse.Namespace, s3=None, transcribe=None) -> Path:
    import boto3  # imported here so --help works without boto3

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"File not found: {video}")
    # out/<clip name>, same folder as hand_landmarks.py: prep_video's _steady suffix is dropped
    out_dir = Path(args.out) if args.out else Path("out") / video.stem.removesuffix("_steady")
    out_dir.mkdir(parents=True, exist_ok=True)

    media = video if args.no_extract else extract_audio(video, out_dir)
    fmt = MEDIA_FORMATS.get(media.suffix.lower())
    if fmt is None:
        sys.exit(f"Amazon Transcribe can't read {media.suffix} files. Use one of: {', '.join(MEDIA_FORMATS)}")

    session = boto3.Session(region_name=args.region)
    s3 = s3 or session.client("s3")
    transcribe = transcribe or session.client("transcribe")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "-" for c in video.stem)[:60]
    job_name = f"andaaz-{safe_stem}-{stamp}"
    input_key = f"{args.prefix}/input/{safe_stem}-{stamp}{media.suffix.lower()}"
    output_key = f"{args.prefix}/transcripts/{job_name}.json"

    print(f"Uploading {media} to s3://{args.bucket}/{input_key}")
    s3.upload_file(str(media), args.bucket, input_key)

    job = {
        "TranscriptionJobName": job_name,
        **language_settings(args.language),
        "MediaFormat": fmt,
        "Media": {"MediaFileUri": f"s3://{args.bucket}/{input_key}"},
        "OutputBucketName": args.bucket,
        "OutputKey": output_key,
    }
    if args.speakers:
        job["Settings"] = {"ShowSpeakerLabels": True, "MaxSpeakerLabels": args.speakers}
    print(f"Starting Transcribe job {job_name} ({args.language})")
    transcribe.start_transcription_job(**job)

    deadline = time.time() + args.timeout
    while True:
        status = transcribe.get_transcription_job(TranscriptionJobName=job_name)["TranscriptionJob"]
        state = status["TranscriptionJobStatus"]
        if state == "COMPLETED":
            break
        if state == "FAILED":
            sys.exit(f"Transcribe job failed: {status.get('FailureReason', 'no reason given')}")
        if time.time() > deadline:
            sys.exit(f"Gave up waiting after {args.timeout}s. Job {job_name} may still finish; "
                     f"its output will be at s3://{args.bucket}/{output_key}")
        print(f"  {state}... waiting")
        time.sleep(args.poll)

    raw = json.loads(s3.get_object(Bucket=args.bucket, Key=output_key)["Body"].read())
    words, text = parse_transcribe_json(raw)

    (out_dir / "transcribe_raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "words.json").write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "transcript.txt").write_text(text + "\n", encoding="utf-8")
    print(f"Done: {len(words)} timed words -> {out_dir / 'words.json'}")
    for w in words[:10]:
        print(f"  {w['start']:7.2f}-{w['end']:7.2f}  {w['word']}")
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
    p.add_argument("video", help="path to the cooking clip (mp4, mov, ...)")
    p.add_argument("--bucket", required=True, help="your S3 bucket name")
    p.add_argument("--region", default=None, help="AWS region (default: your AWS config, e.g. ap-south-1)")
    p.add_argument("--language", default="hi-IN", help="Transcribe language: hi-IN (default), hi, en, ... or auto")
    p.add_argument("--prefix", default="andaaz-se", help="S3 key prefix (default andaaz-se)")
    p.add_argument("--out", default=None, help="output folder (default out/<clip name>)")
    p.add_argument("--speakers", type=int, default=0, help="label up to N speakers (0 = off)")
    p.add_argument("--no-extract", action="store_true", help="upload the file as is instead of extracting audio")
    p.add_argument("--poll", type=float, default=10.0, help="seconds between status checks")
    p.add_argument("--timeout", type=float, default=1800.0, help="max seconds to wait for the job")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
