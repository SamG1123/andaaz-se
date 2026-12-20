# Andaaz Se

Turn an elder's spoken Hindi cooking steps, and the amounts she shows with her hands ("itna sa"), into a recipe a beginner can follow. Built for WeMakeDevs Winter Hacks on AWS.

## Quick start: one command, on your laptop

```bash
python scripts/run_local.py data/my_recording.mp4
```

It makes a 720p copy, writes her Hindi words (faster-whisper), finds her hands (MediaPipe), picks stove frames,
matches her vague amounts with what she said and showed, has the **Strands Agents** recipe agent write the recipe
through a local model (Ollama, `qwen2.5:3b`), and builds `out/my_recording/index.html`: open it in a browser.
Every time on that page plays the video from that moment.

- **Any video, nothing by hand:** with a Gemini key in `.env` (`GEMINI_API_KEY=...`, free from aistudio.google.com), the stove frames are read and the recipe written by Gemini through the same Strands agent. If the flame is hidden and the stove's knob is unusual, add `--knob "how it turns"` for exact heat.
- **Cookbook PDFs:** `cookbook_en.pdf` and `cookbook_hi.pdf`, one language each, with a photo of the finished dish, grouped ingredients, numbered steps with the heat, and the amounts to check with her (printed with Chrome or Edge).
- Steps already done are skipped, so after filling `visual.json` (heat) or `notes.json` (her answers) just run it again.
- No model yet? The recipe step is skipped with the reason, and the page still shows her words, her hands and the heat.
- `--provider gemini` writes the recipe with the same Strands agent on Google Gemini (free key from aistudio.google.com; put `GEMINI_API_KEY=...` in a `.env` file, which is git-ignored). Use it when there is no GPU and no AWS: only her words and the video notes are sent, never the video.
- `--stabilize` steadies a shaky video first (slow). `--provider bedrock`, `--vision bedrock` and `--transcribe aws --bucket ...` use AWS instead.
- Works on any Hindi cooking video. Per stove, mark the knob once if the flame is hidden (see below). It works on a finished recording, not on live video.
- Needs the [Ollama app](https://ollama.com) with `ollama pull qwen2.5:3b` (about 1.9 GB) for the recipe step. `--model qwen2.5:7b` writes better but is very slow without a GPU.

## On AWS: upload from a phone, nothing running on your computer

```bash
aws configure                                   # an IAM user's keys, region us-east-1
python scripts/deploy_aws.py --worker           # needs Docker running; prints the page link
```

- The page (Lambda function URL) shrinks big videos in the browser, then uploads them straight to a private S3 bucket.
- Each upload starts its own Fargate container (S3 -> EventBridge -> ECS) running the whole pipeline: Amazon Transcribe for her words, MediaPipe for her hands, a Bedrock vision model for the stove, and the Strands agent on Bedrock for the recipe in English and Hindi and the cookbook PDFs. Nothing runs between videos.
- Models: `ANDAAZ_BEDROCK_MODEL` (recipe, default Kimi K2.5) and `ANDAAZ_VISION_MODEL` (stove frames, default Nova 2 Lite); set them before deploying to change them.
- A 60-second clip took 1.5 minutes from upload to PDFs. Cost per 13-minute video is roughly $0.45: Transcribe ~$0.31, Bedrock ~$0.10, Fargate ~$0.04.
- The bucket name and the page's upload key are kept in `.env` (git-ignored). Uploaded videos are deleted after 7 days; results stay.

## Day 1: words and hands, each with timestamps

| Script | What it does | Output |
|---|---|---|
| `scripts/transcribe_clip.py` | Pulls the audio out of the clip, uploads it to S3, runs Amazon Transcribe in Hindi (`hi-IN`), downloads the result | `out/<clip>/words.json`, `transcript.txt`, `transcribe_raw.json` |
| `scripts/hand_landmarks.py` | Runs MediaPipe Hand Landmarker on every frame (or every Nth) | `out/<clip>/hands.jsonl`, `hands_summary.json`, optional `hands_preview.mp4` |

Both write into the same `out/<clip name>/` folder (a `_steady` suffix from `prep_video.py` is dropped, so the steadied and original clip share one folder), and both use seconds from the start of the clip, so day 2 can line up a word like "इतना" with the hand shape on screen at that moment.

## Setup (once)

Needs Python 3.10+ and ffmpeg.

```bash
cd andaaz-se
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

On a bare Linux box MediaPipe also needs `sudo apt install libegl1 libgles2`. Windows and Mac need nothing extra.

The hand model (`models/hand_landmarker.task`, about 8 MB) downloads by itself on the first run, from the address in Google's MediaPipe docs (storage.googleapis.com/mediapipe-models).

### AWS

1. Install the AWS CLI and run `aws configure` with an access key for your account. Use region `us-east-1`: the Bedrock model used on day 3 (Amazon Nova Lite) runs there directly, and Transcribe supports Hindi there.
2. Make a bucket (names are global, so add something unique):
   ```bash
   aws s3 mb s3://andaaz-se-<yourname> --region us-east-1
   ```
3. The user behind your access key needs at least this policy (swap in your bucket name):
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {"Effect": "Allow", "Action": ["s3:ListBucket"],
        "Resource": "arn:aws:s3:::andaaz-se-<yourname>"},
       {"Effect": "Allow", "Action": ["s3:PutObject", "s3:GetObject"],
        "Resource": "arn:aws:s3:::andaaz-se-<yourname>/*"},
       {"Effect": "Allow", "Action": ["transcribe:StartTranscriptionJob", "transcribe:GetTranscriptionJob"],
        "Resource": "*"},
       {"Effect": "Allow", "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
        "Resource": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"}
     ]
   }
   ```

4. The upload page sends the video from the browser straight to S3, so the bucket needs a CORS rule. Save this as `cors.json`:
   ```json
   {"CORSRules": [{"AllowedOrigins": ["*"], "AllowedMethods": ["POST"], "AllowedHeaders": ["*"]}]}
   ```
   and run `aws s3api put-bucket-cors --bucket andaaz-se-<yourname> --cors-configuration file://cors.json`. Once you know the Lambda function URL, you can put it in `AllowedOrigins` in place of `*`.

Transcribe bills by audio minute; a few short test clips cost very little, and new accounts get some free minutes.

## Run

```bash
# 1. Hindi words with timestamps (uploads to S3, takes a minute or two)
python scripts/transcribe_clip.py data/test_clip.mp4 --bucket andaaz-se-<yourname> --region us-east-1

# 2. Hand points per frame, plus a preview video with the points drawn
python scripts/hand_landmarks.py data/test_clip.mp4 --stride 2 --preview
```

Useful flags: `--speakers 2` labels who is talking if someone else asks questions; `--stride 2` processes every second frame, which halves the time; `--min-conf 0.3` finds more hands when the light is poor.

### Check the results

- `out/test_clip/transcript.txt`: does the Hindi read right?
- `out/test_clip/words.json`: each word with `start` and `end` in seconds.
- `out/test_clip/hands_preview.mp4`: watch it to see whether the hands are tracked while she shows an amount.
- `out/test_clip/hands_summary.json`: `spans_with_hands` lists the time ranges where hands were seen.

## Test clip for development

Until the real recording is ready, a YouTube cooking clip stands in. Download it on your own machine:

```bash
mkdir -p data
yt-dlp -f "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]" --merge-output-format mp4 -o data/test_clip.mp4 "https://youtu.be/H6CDzJR3jiE"
```

`data/` is in `.gitignore`. That clip is someone else's video, so it is for testing only. The public repo, screenshots and the demo video should use your own recording.

## Offline tests

No AWS account or model needed; fake stand-ins replace S3, Transcribe and the hand model.

```bash
pip install pytest
python -m pytest -q tests
```

## Day 2 and 3 scripts

| Script | What it does |
|---|---|
| `scripts/prep_video.py data/my_halwa.mp4` | steadies a shaky phone video (ffmpeg deshake), scales its long side to 1280 px (portrait or landscape) and fixes the frame rate at 30 fps so hand times line up with word times; no AWS |
| `scripts/watch_stove.py data/my_halwa_steady.mp4 --out out/my_halwa` | keeps the sharpest frame every 3 s and writes `visual.json` (heat, pan, anything being added) for you to fill, or with `--describe` has Bedrock (or `--provider ollama`) read the frames |
| `scripts/align.py out/test_clip --video data/test_clip.mp4` | finds the vague amount words and the moments she adds something without naming it, reads her hand shape around each, writes `aligned.json` and a still per cue. Run it after `watch_stove.py` |
| `scripts/make_recipe.py out/test_clip [--reference ref.txt]` | Strands agent on Amazon Bedrock (Nova Lite) writes `recipe.json` and `recipe.md`. Every detail is labelled: her words, from her hands, seen on video, she told us later, or filled in (not from her, with where it came from). Open questions go to `notes.json` |
| `lambda/app.py` | the upload page, one Lambda function with a function URL. Set `BUCKET`, and `UPLOAD_KEY` to a secret word so strangers can't run up your AWS bill; then share `<function url>/?key=<word>`. The Lambda role needs `s3:PutObject` and `s3:GetObject` on the bucket |
| `scripts/worker.py --bucket ...` | watches `uploads/` in S3 and runs every step for each new video |

### Flame hidden, but the knob is visible

1. `python scripts/watch_stove.py data/my_halwa_steady.mp4 --out out/my_halwa --find-knob` writes `knob_finder.jpg`, a frame with a pixel grid. Read the knob's box from it, a little larger than the knob.
2. Add `--knob-box X,Y,W,H` and describe how your knob works, since stoves differ (on many Indian gas stoves: off points up, a quarter turn left is high, pointing down is low):
   ```bash
   python scripts/watch_stove.py data/my_halwa_steady.mp4 --out out/my_halwa --describe \
       --knob-box 880,610,120,120 --knob "front-right knob; off = pointing up; high = quarter turn left; low = pointing down"
   ```
   Every frame goes to the model with a close-up of the knob. Readings where her hand covers the knob count as unknown.
3. Heat is treated as a setting: each reading holds until a different one, and one odd reading between two agreeing ones is dropped as camera shake. Filling `visual.json` by hand, you only need to note the moments she turns the knob.

### She adds something without saying what or how much

- `watch_stove.py --describe` also notes, per frame, whether something is going into the pan, what it looks like ("yellow powder") and how ("pinch from fingers"). By hand: fill `adding` and `add_how` in `visual.json`.
- `align.py` reads her hand shape at each of those moments, so the amount can still come from her hands.
- The recipe lists it by its look with a guess, e.g. "yellow powder (looks like turmeric)", marked "seen on video, not said", and asks about it under "Ask her about".
- Then ask her: `make_recipe.py` writes every open question to `notes.json`. Fill in her answers and run it again; they appear as "she told us later".

The full step-by-step build guide, with AWS setup and costs, is in the Claude Doc "Andaaz Se build guide".

## Plan

- Day 1: timestamped Hindi words (Transcribe) and hand points (MediaPipe). **This step.**
- Day 2: match words to gestures by time; map a few hand shapes (pinch, cupped palm) to rough amounts.
- Day 3: a Strands agent on Amazon Bedrock writes the beginner recipe, keeping her cues; upload page on S3 + Lambda; test on a second clip.
- Day 4: README, writeup listing AI tools used, demo under 3 minutes, submit.

## If AWS is unavailable

`scripts/transcribe_local.py` (faster-whisper, Hindi) writes the same files as `transcribe_clip.py`, and `make_recipe.py --provider ollama` runs the same Strands agent on a local model. See `submission/FALLBACK.md`.
