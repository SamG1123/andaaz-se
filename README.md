# Andaaz Se (अंदाज़ से)

My nani never measures anything. Ask her how much salt and she says "itna sa" and shows you with her fingers. Ask about the flame and she just turns the knob. So I built this: you upload a video of her cooking (talking in Hindi like she normally does) and you get back a recipe that a beginner can actually follow, in English and in Hindi.

Made for **WeMakeDevs Winter Hacks on AWS**.

- **Try it:** https://7r6paqqhxhcno6m4eg67wzwnam0oayvo.lambda-url.us-east-1.on.aws/
- **Demo video:** https://youtu.be/lUxFKsRThs8

You can upload from your phone, no app or login. There's a limit of 10 videos a day (for everyone combined) and 20 minutes per video, because every video costs me real money on AWS. Uploaded videos get deleted after 7 days.

## What it does

- **Listens to her.** Amazon Transcribe turns her Hindi into text, with a timestamp for every word.
- **Watches her hands.** When she says something vague like "thoda sa" or "itna", it checks what her hand was doing at that moment (pinch, palmful, fistful...) and turns that into an amount like "about 1/2 tsp". If she says the amount herself, her words win.
- **Watches the stove.** It reads the flame from the video, or the knob if the pan hides the flame (you can tell it how your knob turns).
- **Doesn't make stuff up.** Every amount is labelled with where it came from: she said it, from her hands, seen on video, or filled in from a typical recipe. Filled-in things also go in an "Ask her about" list so you can check with her later.
- **Cookbook PDFs.** One in English and one in Hindi. I kept the languages on separate pages on purpose, mixing them on one page was hard to read.

## How it works

![architecture](submission/architecture.png)

1. The page (a Lambda function) gives your browser a signed upload link. If the video is big, the browser shrinks it to 720p first so the upload doesn't take forever.
2. The video goes straight into a private S3 bucket.
3. S3 fires an EventBridge event, which starts a Fargate container just for that video.
4. Inside the container:
   - ffmpeg makes a 720p copy
   - Amazon Transcribe does the Hindi speech to text
   - MediaPipe + OpenCV track her hands
   - Amazon Nova 2 Lite (Bedrock) reads the flame/knob from frames
   - a matching step lines up her words with her hands and the heat
   - a **Strands Agents** agent on Bedrock (Kimi K2.5) writes the recipe, then runs it through a bunch of checks and fixes whatever fails, then writes the Hindi version
   - headless Chromium makes the PDFs
5. Results go back to S3 and the page shows them.

Nothing is running when nobody is uploading, which is why this is cheap. A 13-minute video costs me about $0.45 (Transcribe ~$0.31, Bedrock ~$0.10, Fargate ~$0.04) and takes around 15 minutes.

## Tech stack

- **Frontend:** plain HTML/CSS/JS served from Lambda, [Mediabunny](https://mediabunny.dev) for shrinking videos in the browser
- **AWS:** Lambda (function URL), S3, EventBridge, ECS Fargate, ECR, CloudWatch Logs, Amazon Transcribe, Amazon Bedrock
- **Models:** Kimi K2.5 for the recipe, Nova 2 Lite for the stove frames (both on Bedrock, both can be changed with an env var)
- **Python:** Strands Agents, pydantic, MediaPipe, OpenCV, boto3, ffmpeg, headless Chromium for PDFs

## Deploy it yourself

You need Python 3.10+, ffmpeg, Docker Desktop (running) and the AWS CLI with an IAM user's keys (not root keys). I used `us-east-1`, since all the models I tested are there and Transcribe supports Hindi (`hi-IN`) there.

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

aws configure                     # region us-east-1
python scripts/deploy_aws.py --worker
```

The deploy script creates everything: the bucket, the page, a small VPC, the roles, the container image and the EventBridge rule. At the end it prints the page link. It saves the bucket name and an upload key in `.env`, which is git-ignored. Opening the page with `?key=<that key>` skips the daily limit.

Some settings you can put in `.env` before deploying:

- `ANDAAZ_BEDROCK_MODEL`: the recipe model (default `moonshotai.kimi-k2.5`)
- `ANDAAZ_VISION_MODEL`: the stove model (default `us.amazon.nova-2-lite-v1:0`)
- `ANDAAZ_DAILY_LIMIT`: free uploads per day (default 10)
- `ANDAAZ_KNOB`: a default description of how the stove knob turns

My IAM user had these AWS managed policies: S3, Lambda, IAM, ECS, ECR, VPC, EventBridge, Transcribe, Bedrock and CloudWatch Logs full access. That's more than it strictly needs, but it was a hackathon.

## Run it on your laptop instead

You can also run the whole thing locally on a video file:

```bash
python scripts/run_local.py recipe1.mp4
```

It makes `out/recipe1/index.html` (open it in a browser) and the two PDFs. By default it uses faster-whisper for the speech. For the recipe it uses Gemini if there's a `GEMINI_API_KEY` in `.env`, otherwise a local Ollama model. Without a GPU, Ollama is pretty slow and the small models aren't great, so `--provider bedrock` or Gemini gives much better results. It skips steps that are already done, so re-running is quick.

If the flame is hidden, add `--knob "how your knob turns"`. For example, my nani's stove: `--knob "counter-clockwise: right is off, top-right is low, top is high, left is medium"`.

## Tests

```bash
pip install pytest
python -m pytest -q tests
```

65 tests. They use fake versions of S3, Transcribe and the models, so no AWS account is needed.

## Things that don't work great (yet)

- **Heat from the video is hit or miss.** In my video the camera sees the knob from above at an angle, and "off" and "medium" look basically the same. I tried cropping the knob in every frame with Qwen3-VL (`--auto-knob`, off by default) and it still couldn't tell them apart. So her own words about the flame ("medium aanch", "gas band karo") always come first, and anything read from the video is labelled "seen on video".
- **It only works on recorded videos**, not live.
- **Hindi only for now.** Transcribe supports other Indian languages though, so that's next.
- **Small amounts are guesses.** A "pinch" from her hand is a range, not an exact number. That's why everything is labelled and the unclear stuff goes to "Ask her about".

## Folder guide

- `scripts/`: the pipeline (`prep_video`, `transcribe_clip`, `hand_landmarks`, `watch_stove`, `align`, `make_recipe`, `make_cookbook`), plus `worker.py` (the Fargate side), `deploy_aws.py` and `run_local.py`
- `lambda/app.py`: the upload page and results API
- `tests/`: offline tests
- `submission/`: demo script, writeup, architecture diagram
- `examples/`: a reference recipe you can pass with `--reference` on local runs, to fill gaps

## What's next

- Remember each person's "itna" (her pinch vs my pinch)
- Let the family fix an amount on the page and regenerate
- More languages
- Maybe a live mode that follows along while she cooks
