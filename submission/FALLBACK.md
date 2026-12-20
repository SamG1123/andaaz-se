# If the AWS review hasn't finished by Saturday midday (Dec 19, 12:00 IST)

Run the same pipeline on your laptop with one command: `python scripts/run_local.py recipe1.mp4`. It skips finished steps, skips the recipe step with the reason if the model isn't there yet, and always builds `out/<clip>/index.html`.

| AWS part | Laptop fallback | Command |
|---|---|---|
| Amazon Transcribe | faster-whisper, Hindi | `py -3.12 -m pip install faster-whisper` then `python scripts/transcribe_local.py data/my_clip_steady.mp4 --out out/my_clip` |
| Bedrock (recipe agent) | Strands Agents with Ollama | Install Ollama for Windows, run `ollama pull qwen2.5:3b`, `py -3.12 -m pip install ollama`, then `python scripts/make_recipe.py out/my_clip --provider ollama --reference reference_recipe.txt` |
| Bedrock (flame reading) | Your own notes | Fill visual.json by hand (guide 2.5) |
| S3 + Lambda page | Open recipe.md | Show recipe.md or the page in the demo |

Notes:
- The first faster-whisper run downloads the "medium" model, about 1.5 GB. qwen2.5:3b is about 1.9 GB. On a laptop CPU, qwen2.5:7b (4.7 GB) took over an hour per recipe and never finished, so 3b is the default; pass `--model qwen2.5:7b` on a machine with a GPU.
- WeMakeDevs' Dec 18 mail says you can "try a cloud service or run an AWS open-source tool locally". Strands Agents is AWS's open-source agent SDK, so the fallback still uses AWS. I couldn't read the hackathon page's full rules, so check them once before you submit.
- If the review clears later, rerun with the defaults (no `--provider`, transcribe_clip.py) and swap the demo's [B] lines for [A].
