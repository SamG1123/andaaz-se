# Andaaz Se: turning my mom's "itna sa" into a recipe anyone can follow

**Live:** https://7r6paqqhxhcno6m4eg67wzwnam0oayvo.lambda-url.us-east-1.on.aws/
**Code:** https://github.com/SamG1123/andaaz-se
**Demo:** [YouTube link]

## About the project

Every winter the same dishes come back at home: gajar ka halwa, sarson ka saag, and matar kachori once the fresh peas show up. And every winter I realise I can't make any of them without my mom standing next to me. She doesn't measure. It's "itna sa namak", "thoda sa hing", a pinch shown with her fingers, and the flame turned down without saying anything. I tried recording her on my phone once, but you can't really cook from a video where the amounts are hand gestures.

Andaaz Se ("by estimate") fixes that. You film her cooking and talking in Hindi like she normally does, upload the video from your phone, and about 15 minutes later you get:

- a recipe with ingredients and numbered steps, in **English and in Hindi** (separate, never mixed on one page)
- amounts for her vague words, read from **what her hands were doing** at that moment
- the **flame level** for each step, from the video or from the knob if the pan hides the flame
- a label on every amount showing where it came from: **she said it, from her hands, seen on video, or filled in**. Nothing gets put in her mouth.
- an **"Ask her about" list** for whatever it couldn't figure out, so you can call her and check
- two **printable cookbook PDFs**

It's for people like me: someone in a hostel or another city who wants to cook the food they grew up with, without calling home for every step. And it saves the recipe properly, which nobody in my family has ever done.

## Tech stack and architecture

![architecture](architecture.png)

- **Frontend:** one HTML page (plain HTML/CSS/JS) served by Lambda. Big phone videos are shrunk to 720p in the browser before upload using WebCodecs (through Mediabunny), so uploads are way faster.
- **Worker:** one Python container that runs the whole pipeline:
  1. **ffmpeg** makes a 720p copy
  2. **Amazon Transcribe** turns her Hindi (`hi-IN`) into words with timestamps
  3. **MediaPipe + OpenCV** track her hands; hand shape is mapped to rough amounts (pinch, palmful, fistful)
  4. **Amazon Nova 2 Lite** looks at frames to read the flame or the knob, and notices when something goes into the pan without being named
  5. an **alignment step** matches each "itna" / "thoda" to her hands and the heat at that moment
  6. a **Strands Agents** agent writes the recipe as structured output (pydantic). The code then checks it (impossible amounts like "3 spoons of hing", ingredients used in a step but missing from the list, wrong source labels) and sends it back to the agent until it passes. Then it writes the Hindi version.
  7. **headless Chromium** prints the cookbook PDFs
- 65 offline tests with fake S3, Transcribe and models.

## How I used AWS

Everything runs on AWS, and nothing runs when nobody's uploading:

- **AWS Lambda** (function URL): serves the page, hands out a signed S3 upload form, and returns results. It also enforces a daily limit of 10 free uploads so a public link can't blow up my bill.
- **Amazon S3**: private bucket for uploads and results. Uploads expire after 7 days.
- **Amazon EventBridge**: an "object created" event on `uploads/` starts the worker.
- **Amazon ECS on AWS Fargate**: one task per video (4 vCPU, 8 GB). It stops when the video is done.
- **Amazon ECR**: stores the worker image. A lifecycle rule keeps only the 2 newest.
- **Amazon CloudWatch Logs**: the worker's logs.
- **Amazon Transcribe**: Hindi speech to text with word timings.
- **Amazon Bedrock**: Kimi K2.5 behind the Strands agent for the recipe, and Nova 2 Lite for the stove frames. Both can be swapped with one env var.
- **Strands Agents**: AWS's open-source agent SDK, used for the recipe agent and its gesture-to-amount tool.
- One script (`scripts/deploy_aws.py --worker`) creates all of it, including a small VPC, roles limited to this bucket and these services, and the EventBridge rule.

Cost for a 13-minute video is about **$0.45** (Transcribe ~$0.31, Bedrock ~$0.10, Fargate ~$0.04), plus a few cents a month for storage.

## Learning and growth

- **Test models on your own data before picking one.** I ran 7 Bedrock models on the same video: Nova Lite, Nova Pro, Nova 2 Lite, DeepSeek V3.2, gpt-oss-120b, Qwen3-Next and Kimi K2.5. The first one I picked (Nova Lite) couldn't produce the structured recipe at all. Some were slow (DeepSeek took 6 minutes and made 41 steps). Some made things up, like celery in a kachori. Kimi K2.5 was fast (about 1.5 minutes), kept the labels honest, and wrote good Hindi.
- **Don't trust the first draft from an LLM.** It happily wrote "2-3 spoons of hing" because her hand was near the spice box. Adding checks in code that send the recipe back to the agent made a much bigger difference than tweaking the prompt.
- **Some answers just aren't in the video.** In my video the knob is seen from above at an angle, and "off" and "medium" look the same. I even tried finding and cropping the knob in every frame with Qwen3-VL. It found the knob in 227 of 266 frames, but the readings didn't get better. So I made her words about the flame the main source, and everything read from video is labelled.
- **Design for cost from the start.** Shrinking videos in the browser, preparing the video faster (10 minutes down to 2), one container per video instead of an always-on server, and a daily upload limit took the cost from "I can't leave this public" to about 45 cents a video.
- **AWS accounts can get stuck.** My main account was suspended in the middle of the hackathon. When it came back, it was still blocked from Lambda, Transcribe and Fargate by an organization policy. So I built and deployed everything on my older account. Because the deploy script creates everything from scratch, switching accounts would only take one command.

## What's next

- Learn each person's "itna" (her pinch isn't my pinch)
- Let the family correct an amount on the page and regenerate the recipe
- More Indian languages (Transcribe supports several)
- A live mode that follows along while she cooks

## AI tools I used

- **Claude (Claude Code):** helped me plan the project, write and debug the code and tests, set up the AWS deployment, design the page, and draft the docs and this writeup.
- **In the app itself:** Kimi K2.5 and Amazon Nova 2 Lite on Amazon Bedrock, Amazon Transcribe, and MediaPipe's hand model. While testing I also tried Google Gemini and local Ollama models (Qwen 2.5).
