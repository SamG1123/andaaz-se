# Andaaz Se: turning a grandmother's "itna sa" into a recipe anyone can follow

<!-- Draft for Sam. Fill the [brackets], then delete the one path in "How AWS fits" that you did not use. -->

## The problem

Winter is when families cook together. It's when [dish, e.g. gajar ka halwa / sarson ka saag / til laddoo] comes out, and when we finally watch the people who make it best. But family recipes live in hands, not on paper. My [grandmother / mother] cooks by andaaz: "itna sa namak", "thoda sa ghee", a pinch shown with her fingers, the flame turned down without a word. Record her on a phone and you get a video nobody can cook from.

## What Andaaz Se does

You record her cooking and talking in Hindi, the way she normally does. Andaaz Se turns that one video into a beginner recipe:

- **Her words, timed.** The Hindi speech becomes text with a time for every word.
- **Her hands, read as amounts.** When she says "itna" or "thoda" and shows a pinch or a handful, hand tracking reads the gesture at that moment and turns it into an amount like "about 1/8 tsp". When she names the amount herself ("थोड़ा सा, आधा चम्मच"), her words win.
- **What she doesn't say.** The video is sampled for the stove, so the heat and what's in the pan are noted even when she never mentions them. When the pan hides the flame, the heat is read from the stove knob, which is followed through the video as the phone moves.
- **What's missing, filled in honestly.** Gaps are filled only from a published recipe for the same dish, and every filled detail is labelled "filled in, not from her". Anything still unclear goes in an "Ask her about" list.

The result is a web page with ingredients, numbered steps, the flame for each step, a still of her hand for each vague amount, the heat over time, and her original Hindi words under each step. Every time on the page plays the video from that moment. One command (`scripts/run_local.py`) goes from video to page.

## How AWS fits

<!-- PATH A: the AWS account is working -->
- **Amazon S3** stores the uploaded video and every result.
- **Amazon Transcribe** (hi-IN) turns her Hindi into timed words.
- **Strands Agents** (AWS's open-source agent SDK) runs the recipe agent, with a tool that converts a gesture into an amount.
- **Amazon Bedrock (Nova Lite)** is the model behind the agent, and also reads the stove frames for the flame level.
- **AWS Lambda** (function URL) serves the upload page and hands out a pre-signed S3 upload link.

<!-- PATH B: the AWS account review has not finished -->
- **Strands Agents**, AWS's open-source agent SDK, runs the recipe agent locally with a local model (Ollama), with the same gesture-to-amount tool.
- The code is written for **Amazon Transcribe, Amazon Bedrock, S3 and Lambda** (see `scripts/transcribe_clip.py`, `scripts/make_recipe.py`, `lambda/app.py`). My AWS account was suspended during the hackathon, so the demo runs the local fallbacks: faster-whisper for Hindi speech and Ollama for the model. Switching back is one flag: `--provider bedrock`.

Hand tracking (MediaPipe) and video steadying (ffmpeg) run on the laptop in both paths.

## Hard parts

- **Amounts are gestures, not words.** "Itna" means nothing without the hand. Matching each vague word to the hand pose in the same second was the core of the project.
- **Home video is shaky.** Phone footage is steadied before hand tracking, blurry frames are skipped, and the stove knob is found again in every frame as the camera moves.
- **The flame is under the pan.** In my recording the kadhai hides the flame the whole time, so the heat comes from the knob. One check that it works: the knob reads OFF right after she says "गैस बंद कर देंगे".
- **Her hands are usually busy.** On a real recording she mostly measured with spoons and jars, so a "pinch" was often just her fingers on a spoon. The pipeline now trusts the amount she says over her hands, marks weak hand readings, and asks about the rest.
- **Not putting words in her mouth.** It was tempting to let the model "fix" the recipe. Instead every line says where it came from: her words, her hands, the video, or filled in.

## What's next

- Let the family correct an amount once, and remember her personal "itna" for next time.
- English and Hinglish output side by side.
- A live mode that follows along while she cooks, instead of after the recording.
- More languages (Transcribe supports several Indian languages).

## AI tools I used

<!-- The rules ask you to list every AI tool you used. Keep this honest and complete. -->
- Claude: helped plan the project, write and test the code, and draft the guide and this writeup.
- [any other tool you used]

## Links

- Repo: [public GitHub link]
- Demo: [YouTube link, under 3 minutes]
