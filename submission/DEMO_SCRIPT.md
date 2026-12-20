# Andaaz Se: demo video script

Under 3:00 (target 2:55), about 420 spoken words at a steady pace. It follows the four points the
submission form asks for: about the project, tech stack and architecture, how AWS is used, learning
and growth. Put a 1-second title card with each heading at the start of its section, so judges can
see each point is covered.

Fill in the [brackets] with your own details before recording.

## Before you record

1. **Make a fresh result about 30 minutes before.** Open the page with your own link (`?key=` from `.env`), upload `recipe1.mp4` (the page shrinks it first) and leave the tab open. When it's done, the address bar holds a `?id=...` link: that is the result you show. Results are deleted after 7 days, so redo this if you record later.
2. **Record the upload on your phone** (Android: Quick Settings > Screen record; iPhone: Control Centre > Screen Recording), with a short clip so there's no waiting.
3. **Record the rest on the laptop** with the Xbox Game Bar (Win+G) or OBS. Browser zoom 125%, other tabs closed, notifications off.
4. **Open these in tabs:** the result link, the two PDFs (download them from the result), `submission/architecture.png` full screen, CloudWatch log group `/ecs/andaaz-se-worker` with a run's log, and `scripts/make_recipe.py` at line 268 (the Strands `Agent(...)`).
5. **Cut the waiting.** Show 2 seconds of the progress list, then cut to the finished result.

## The script

| Time | On screen | You say |
|---|---|---|
| 0:00-0:12 | Her video, sound on: the moment she says "थोड़ा सा" and shows it with her hand. Freeze on the hand. | "This is my [nani], making matar kachori. Ask her how much hing, and she says 'thoda sa'. Andaaz se. By feel." |
| | **Title card: About the project** | |
| 0:12-0:30 | The page's top: the big "इतना सा", then it changes to "means about ½ teaspoon of salt". | "Every winter the same dishes come back: gajar ka halwa, sarson ka saag, these kachoris when fresh peas arrive. The recipe lives in one person's hands. Andaaz Se is for the grandchild who wants to cook them: in a hostel, in another city, or next winter, when she isn't there to ask." |
| 0:30-0:42 | **Phone recording:** open the link, choose the clip, open "Can't see the flame?", type the knob description, tap Make the recipe. Then 2 seconds of the progress list. | "You film her cooking the way she always does and upload it from your phone. No app, no account. Her pan hides the flame, so I say how her knob turns." |
| 0:42-1:00 | The finished English result: the ingredients with their underlines. Point at the key, a yellow "from her hands" amount, then a grey dashed "filled in" one. | "Every amount says where it came from. Plain: she said it. Yellow: from her hands, matched to the moment she said 'itna sa'. Grey: she never said, so it's filled in and marked, never put in her mouth." |
| 1:00-1:12 | The Method: "Flame: medium", then "Flame: high", a green "Watch for". Then the yellow "Ask her about" box. | "Each step has the flame and what to watch for. And what it couldn't work out becomes questions to ask her next time you call." |
| 1:12-1:22 | Tap हिंदी: the recipe switches to Hindi, her words under each step. Then the two PDFs side by side. | "It's in English and in Hindi, never mixed on one page, and both come as a printable cookbook." |
| | **Title card: Tech stack and architecture** | |
| 1:22-1:52 | `architecture.png` full screen. Point along it: phone, Lambda, S3, EventBridge, then down the numbered steps in the Fargate box. | "The page is plain HTML and JavaScript. The phone shrinks the video before upload. Everything else is Python in one container: ffmpeg for the video, MediaPipe and OpenCV for her hands, an alignment step that ties her words to her hands and the heat, a Strands agent that writes the recipe, and headless Chromium for the PDFs." |
| | **Title card: How it uses AWS** | |
| 1:52-2:20 | Still the diagram, pointing at each AWS box. Then 3 seconds of the CloudWatch log going through the steps, and 3 seconds of the Strands `Agent(...)` code. | "It all runs on AWS. Lambda serves the page and a signed upload form. The video lands in S3, and EventBridge starts a Fargate container for that one video. Amazon Transcribe turns her Hindi into words with timings. On Amazon Bedrock, Nova reads the stove, and Kimi K2.5 drives the Strands agent. Nothing runs between videos: about forty-five cents for a thirteen-minute video." |
| | **Title card: What I learned** | |
| 2:20-2:47 | Simple text on screen, one line at a time: "7 models tried on the same video", "checks that send the recipe back", "her words beat the camera". | "Three things. Pick models by testing them: I ran seven Bedrock models on this same video, and the first one I picked couldn't produce the recipe format at all. Don't trust the first draft: the agent's recipe goes through checks, like 'three spoons of hing', and comes back until it's fixed. And some answers aren't in the pixels: from this camera angle, off and medium on the knob look the same. So her words come first, and anything read from video is labelled as such." |
| 2:47-2:55 | Back to her video, the kachoris, then the page link on screen. | "Andaaz Se. Her recipe, in her andaaz, for whoever cooks it next winter." |

## Checks before you upload to YouTube

- Under 3:00 in total, and all four title cards are in.
- AWS is on screen (the diagram, the CloudWatch log, the Strands code) and named out loud.
- The page link is on screen at the end: https://7r6paqqhxhcno6m4eg67wzwnam0oayvo.lambda-url.us-east-1.on.aws/ (never the `?key=` version).
- Her face and voice: check she's happy for the video to be seen. If not, keep the clips of her short.
- Upload as Unlisted or Public, not Private, so the judges can open it.
