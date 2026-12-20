# Andaaz Se: demo video script

Target 2:45, hard limit under 3:00. About 380 spoken words, a calm pace.
Fill in the [brackets] with your own details before recording.

## Before you record

1. **Make a fresh result about 30 minutes before.** Open the page with your own link (`?key=` from `.env`), upload `recipe1.mp4` (the page shrinks it first) and leave the tab open. When it is done, the address bar holds a `?id=...` link. Copy it: that is the result you show. Results are deleted after 7 days, so redo this if you record later.
2. **Record the upload part on your phone** (Android: Quick Settings > Screen record; iPhone: Control Centre > Screen Recording). Use a short clip so you're not waiting, e.g. the first minute of the video.
3. **Record the rest on the laptop** with the Xbox Game Bar (Win+G) or OBS. Browser zoom 125%, other tabs closed, notifications off.
4. **Have these open in tabs:** the result link, the English and Hindi PDFs (download them from the result), the AWS console on S3 (bucket `andaaz-se-5fd24552`), ECS (cluster `andaaz-se`) and the CloudWatch log group `/ecs/andaaz-se-worker`.
5. **Cut the waiting.** Processing takes about 15 minutes for the full video; show 2 seconds of the progress list, then cut to the done result.

## The script

| Time | On screen | You say |
|---|---|---|
| 0:00-0:15 | Her video, sound on: the moment she says "थोड़ा सा" and shows it with her hand. Freeze on her hand. | "This is my [nani], making matar kachori, a winter dish she makes when fresh peas come in. Ask her how much hing, and she says 'thoda sa'. Andaaz se. By feel." |
| 0:15-0:35 | Slow scroll of the page's top: the big "इतना सा", then it changes to "means about ½ teaspoon of salt". | "Every winter, families get together and the same dishes come back: gajar ka halwa, sarson ka saag, these kachoris. The recipes live in one person's hands. Andaaz Se is for the grandchild who wants to cook them: in a hostel, in another city, or next winter, when she isn't standing next to you." |
| 0:35-0:55 | **Phone recording:** open the link, tap Choose a video, pick the clip, open "Can't see the flame?", type the knob description, tap Make the recipe. The progress list appears. | "You film her cooking and talking, the way she always does, and upload it from your phone. No app, no account. Her pan hides the flame here, so I tell it how her stove knob turns." |
| 0:55-1:05 | The numbered progress list, then a quick cut to the finished result. | "It listens, watches her hands, watches the stove, and writes the recipe. Fifteen minutes for a thirteen-minute video." |
| 1:05-1:35 | The result in English: the title, then the ingredients and their coloured underlines. Point at the key, then a yellow "from her hands" amount, then a grey dashed "filled in" one. | "Every amount says where it came from. Plain: she said it. Yellow: it came from her hands: when she says 'thoda sa', it checks what her hand was doing at that moment. Grey: she never said, so it's filled in from a typical recipe and marked, never put in her mouth." |
| 1:35-1:55 | Scroll the Method: point at "Flame: medium", then "Flame: high", then a green "Watch for". Then scroll to the hand stills. | "Each step has the flame and what to look for, read from the knob or from what she says. These are the moments her hands showed an amount." |
| 1:55-2:05 | Scroll to the yellow "Ask her about" box. | "And here's what it couldn't work out: questions to ask her next time you call." |
| 2:05-2:20 | Tap हिंदी: the whole recipe switches to Hindi, with her own words under each step. Then open the two PDFs side by side. | "It's in English and in Hindi, never mixed on one page, and both come as a printable cookbook." |
| 2:20-2:45 | The AWS part. Show, a few seconds each: the S3 bucket with `uploads/`, ECS with a task running, the CloudWatch log lines going through the steps, then `scripts/make_recipe.py` at the Strands `Agent(...)` call. | "It all runs on AWS. The page is a Lambda function. The video goes to S3, which starts a Fargate container for that one video. Amazon Transcribe gets her Hindi, MediaPipe follows her hands, Nova reads the stove, and a Strands agent on Amazon Bedrock writes the recipe and checks its own work. Nothing runs between videos: about forty-five cents for this one." |
| 2:45-2:55 | Back to her video, the last shot of the kachoris, then the page link on screen. | "Andaaz Se. Her recipe, in her andaaz, for whoever cooks it next winter." |

## Checks before you upload to YouTube

- Under 3:00 in total.
- AWS is on screen (console, logs and the Strands code) and named out loud.
- The page link is on screen at the end: https://7r6paqqhxhcno6m4eg67wzwnam0oayvo.lambda-url.us-east-1.on.aws/ (never the `?key=` version).
- Her face and voice: check she's happy for the video to be public, or upload it as Unlisted.
- Upload as Unlisted or Public, not Private, so the judges can open it.
