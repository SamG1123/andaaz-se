# Andaaz Se demo script (target 2:40, hard limit under 3:00)

<!-- Record the screen with OBS or the Xbox Game Bar (Win+G). Talk over it in English or Hinglish.
     Lines in [A] are for the AWS path, [B] for the fallback path. Read only one of them. -->

| Time | On screen | You say |
|---|---|---|
| 0:00-0:15 | 5 seconds of her cooking, sound on, her hand showing "itna sa" | "This is my [grandmother] making [dish]. Ask her how much salt and she says 'itna sa'. Andaaz Se turns that into a recipe anyone can follow." |
| 0:15-0:30 | [A] The upload page, pick the video, press upload. [B] The terminal: `python scripts/run_local.py recipe1.mp4` and the steps scrolling | "I record her cooking and talking in Hindi, the way she normally does. One video in, one command." |
| 0:30-1:05 | [A] AWS console: the S3 bucket with the video, then the Transcribe job, then the Hindi transcript. [B] Terminal running the scripts, then words.json with Hindi words and times | [A] "The video lands in S3. Amazon Transcribe turns her Hindi into words with a time for every word." [B] "Her Hindi becomes words with a time for every word. My AWS account was under review this week, so this runs locally, and it switches to Amazon Transcribe with one flag." |
| 1:05-1:35 | The "Her itna sa" cards on the results page: a still next to the Hindi word and what it became | "When she says 'thoda sa', hand tracking checks her hand in that same second. When she names the amount herself, her words win." |
| 1:35-1:55 | Knob close-ups, then the heat bar on the page; click the OFF part to play that moment | "The pan hides the flame, so it reads the knob, following it as the phone moves. Here it reads off, right when she says 'gas band kar denge'." |
| 1:55-2:20 | [A] The Strands agent code for a few seconds, then the Bedrock model id. [B] The same agent code, then the Ollama model | [A] "A Strands agent on Amazon Bedrock writes the recipe, with a tool that turns gestures into amounts." [B] "A Strands agent, AWS's open-source agent SDK, writes the recipe with a tool that turns gestures into amounts." |
| 2:20-2:40 | The finished recipe page: an ingredient tagged "from her hands", a step tagged "seen on video", a line tagged "filled in, not from her" | "Every line says where it came from: her words, her hands, the video, or filled in from a published recipe. Nothing gets put in her mouth." |
| 2:40-2:50 | The recipe page, slowly scrolling | "Andaaz Se. Her recipe, in her andaaz, for whoever cooks it next winter." |

Checks before you upload to YouTube:
- Under 3:00 total.
- AWS is visible on screen at least once (console in [A], Strands code in [B]).
- Upload as Unlisted or Public, not Private, so judges can open it.
