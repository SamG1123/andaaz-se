"""Andaaz Se upload page: one AWS Lambda function behind a function URL.

GET  /             the page
POST /upload       returns a short-lived S3 upload form for one video (uploads/<id>.mp4)
GET  /result/<id>  status.json; once the worker is done, also recipe.json and a link to the
                   still of her hand for each amount cue

Environment variables: BUCKET (required), MAX_MB (default 200), UPLOAD_KEY (optional),
DAILY_LIMIT (default 10).
Anyone can upload, but every upload starts paid Transcribe, Fargate and Bedrock work, so open
uploads stop after DAILY_LIMIT videos in 24 hours. The owner's link, <function url>/?key=<UPLOAD_KEY>,
skips that limit. DAILY_LIMIT=0 makes the key required for every upload.
Runtime: Python 3.12, handler app.handler. boto3 is already in the Lambda runtime.
"""
import hmac
import json
import os
import re
import time
import uuid

_s3 = None


def s3():
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def respond(status, body, ctype="application/json"):
    if not isinstance(body, str):
        body = json.dumps(body, ensure_ascii=False)
    return {"statusCode": status, "headers": {"Content-Type": ctype, "Cache-Control": "no-store"}, "body": body}


def read_json(key):
    try:
        return json.loads(s3().get_object(Bucket=os.environ["BUCKET"], Key=key)["Body"].read())
    except Exception as e:  # missing key or no access
        if "NoSuchKey" in str(e) or "Not Found" in str(e) or "AccessDenied" in str(e):
            return None
        raise


def hand_stills(bucket, vid):
    """One entry per amount cue that has a still, with a link valid for an hour (the bucket stays private)."""
    aligned = read_json(f"results/{vid}/aligned.json") or {}
    items = [(c.get("phrase", ""), c.get("start"), c) for c in aligned.get("cues", [])]
    items += [(f"(not said) {a.get('looks_like', '')}", a.get("t"), a) for a in aligned.get("adds", [])]
    out = []
    for phrase, at, c in sorted(items, key=lambda x: x[1] or 0):
        if not c.get("still"):
            continue
        url = s3().generate_presigned_url("get_object", ExpiresIn=3600,
                                          Params={"Bucket": bucket, "Key": f"results/{vid}/{c['still']}"})
        out.append({"phrase": phrase, "gesture": c.get("gesture", ""),
                    "amount": c.get("amount_guess", ""), "at": at, "image": url})
    return out


def cookbook_links(bucket, vid):
    """Links (valid for an hour) to the cookbook PDFs the worker made, by language."""
    out = {}
    for lang in ("en", "hi"):
        key = f"results/{vid}/cookbook_{lang}.pdf"
        try:
            s3().head_object(Bucket=bucket, Key=key)
        except Exception:
            continue
        out[lang] = s3().generate_presigned_url("get_object", ExpiresIn=3600, Params={"Bucket": bucket, "Key": key})
    return out


def upload_knob(event) -> str:
    """The knob description from the upload request, made safe for S3 metadata (ASCII, short)."""
    import base64
    from urllib.parse import quote
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8", "replace")
    try:
        text = str(json.loads(body).get("knob") or "") if body else ""
    except (ValueError, AttributeError):
        text = ""
    return quote(" ".join(text.split())[:300], safe=" ,.;:=()-'")


def key_ok(event):
    """True for the owner's link (the right ?key=). With no UPLOAD_KEY set, nobody is the owner."""
    want = os.environ.get("UPLOAD_KEY", "")
    if not want:
        return False
    got = (event.get("queryStringParameters") or {}).get("key", "")
    return hmac.compare_digest(got.encode(), want.encode())


def uploads_today(bucket) -> int:
    """Videos uploaded in the last 24 hours (uploads expire after 7 days, so this list stays short)."""
    since, count, token = time.time() - 86400, 0, None
    while True:
        kw = {"Bucket": bucket, "Prefix": "uploads/", **({"ContinuationToken": token} if token else {})}
        page = s3().list_objects_v2(**kw)
        count += sum(1 for o in page.get("Contents", []) if o["LastModified"].timestamp() >= since)
        if not page.get("IsTruncated"):
            return count
        token = page.get("NextContinuationToken")


def handler(event, context):
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "GET"), event.get("rawPath", "/")
    bucket = os.environ["BUCKET"]
    max_bytes = int(float(os.environ.get("MAX_MB", "200")) * 1024 * 1024)

    if method == "GET" and path == "/":
        return respond(200, PAGE, "text/html; charset=utf-8")

    if method == "POST" and path == "/upload":
        if not key_ok(event):
            limit = int(os.environ.get("DAILY_LIMIT", "10"))
            if limit <= 0:
                return respond(403, {"error": "Uploads are closed right now."})
            if uploads_today(bucket) >= limit:
                return respond(429, {"error": f"Today's {limit} free uploads are used up. Try again tomorrow."})
        vid = uuid.uuid4().hex[:12]
        knob = upload_knob(event)  # how her stove's knob turns, if the uploader said; travels with the video
        fields = {"Content-Type": "video/mp4", **({"x-amz-meta-knob": knob} if knob else {})}
        form = s3().generate_presigned_post(
            Bucket=bucket, Key=f"uploads/{vid}.mp4",
            Fields=fields,
            Conditions=[{k: v} for k, v in fields.items()] + [["content-length-range", 1, max_bytes]],
            ExpiresIn=600,
        )
        return respond(200, {"id": vid, "url": form["url"], "fields": form["fields"]})

    m = re.fullmatch(r"/result/([0-9a-f]{12})", path)
    if method == "GET" and m:
        vid = m.group(1)
        status = read_json(f"results/{vid}/status.json") or {"id": vid, "status": "waiting for the worker"}
        if status.get("status") == "done":
            status["recipe"] = read_json(f"results/{vid}/recipe.json")
            status["recipe_hi"] = read_json(f"results/{vid}/recipe_hi.json")
            status["hands"] = hand_stills(bucket, vid)
            status["pdfs"] = cookbook_links(bucket, vid)
        return respond(200, status)

    return respond(404, {"error": "not found"})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Andaaz Se</title>
<meta name="description" content="Turn a video of someone cooking in Hindi into a recipe a beginner can follow, with her 'itna sa' turned into real amounts.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Mukta:wght@400;500;700&family=Tiro+Devanagari+Hindi:ital@0;1&display=swap" rel="stylesheet">
<style>
:root{
  --tile:#FBFCFE; --cobalt:#1E3F8F; --cobalt-soft:#E8EDF8; --ink:#1A2238; --steel:#5B6478; --rule:#D5DAE5;
  --haldi:#E3A51B; --haldi-soft:#FBE7B0; --mirchi:#B3261E;
  --serif:"Tiro Devanagari Hindi", Georgia, serif; --sans:"Mukta", system-ui, sans-serif;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--tile);color:var(--ink);font:400 1.0625rem/1.6 var(--sans)}
main{max-width:42rem;margin:0 auto;padding:0 1.25rem 4rem}
a{color:var(--cobalt)}
:focus-visible{outline:3px solid var(--haldi);outline-offset:2px;border-radius:4px}
h1,h2,h3{font-family:var(--serif);font-weight:400;line-height:1.15;margin:0}
h2{font-size:1.9rem;margin-bottom:.75rem}
h3{font-size:1.35rem;margin:2.25rem 0 .75rem}
p{margin:0 0 1rem}
.quiet{color:var(--steel)}
.small{font-size:.9rem}

/* hero: her words, then what they mean */
.hero{padding:3.5rem 0 2.5rem}
.name{font:700 1rem/1 var(--sans);color:var(--cobalt);margin-bottom:2.5rem;display:flex;gap:.5rem;align-items:baseline}
.name span{font:400 1.25rem/1 var(--serif)}
.said{font-family:var(--serif);color:var(--cobalt);font-size:clamp(3.75rem,17vw,7.5rem);line-height:1;margin:0;min-height:1.1em}
.means{font:500 clamp(1.25rem,4.5vw,1.75rem)/1.3 var(--sans);margin:.75rem 0 1.75rem;min-height:1.3em}
.means u{text-decoration:none;box-shadow:inset 0 -.38em 0 var(--haldi-soft);padding:0 .1em}
.swap{transition:opacity .45s ease}
.swap.out{opacity:0}
.hero p.lede{font-size:1.15rem;max-width:34rem}

/* upload */
.upload{border-top:1px solid var(--rule);padding-top:2.25rem}
.drop{display:block;border:2px dashed #9FB0D6;border-radius:14px;background:#fff;padding:2rem 1.25rem;text-align:center;cursor:pointer;transition:border-color .2s,background .2s}
.drop:hover,.drop.over{border-color:var(--cobalt);background:var(--cobalt-soft)}
.drop input{position:absolute;width:1px;height:1px;opacity:0}
.drop:focus-within{outline:3px solid var(--haldi);outline-offset:2px}
.drop b{display:block;font:400 1.5rem/1.2 var(--serif);color:var(--cobalt);margin-bottom:.25rem}
.picked{font-weight:500;color:var(--ink)}
details.knob{margin:1.25rem 0}
details.knob summary{cursor:pointer;color:var(--cobalt);font-weight:500}
details.knob textarea{width:100%;margin-top:.6rem;font:inherit;font-size:1rem;padding:.6rem .75rem;border:1px solid var(--rule);border-radius:8px;background:#fff;color:var(--ink)}
.go{display:inline-block;font:700 1.1rem/1 var(--sans);color:#fff;background:var(--cobalt);border:0;border-radius:999px;padding:.95rem 1.75rem;cursor:pointer}
.go:hover{background:#17327A}
.go:disabled{opacity:.45;cursor:default}
.msg{margin-top:1rem;min-height:1.6em}
.msg.bad{color:var(--mirchi);font-weight:500}

/* progress: a real sequence, so numbered */
.progress{margin-top:2rem}
.stages{list-style:none;padding:0;margin:0 0 1rem;counter-reset:s}
.stages li{counter-increment:s;display:flex;gap:.85rem;align-items:center;padding:.4rem 0;color:var(--steel)}
.stages li::before{content:counter(s);flex:none;width:1.9rem;height:1.9rem;border-radius:50%;border:1.5px solid var(--rule);display:grid;place-items:center;font:500 .95rem/1 var(--sans)}
.stages li.done{color:var(--ink)}
.stages li.done::before{content:"✓";background:var(--cobalt);border-color:var(--cobalt);color:#fff}
.stages li.now{color:var(--ink);font-weight:700}
.stages li.now::before{border-color:var(--cobalt);color:var(--cobalt);animation:pulse 1.6s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 6px var(--cobalt-soft)}}

/* recipe */
.recipe{margin-top:3rem;border-top:1px solid var(--rule);padding-top:2rem}
.langs{display:inline-flex;border:1.5px solid var(--cobalt);border-radius:999px;overflow:hidden;margin-bottom:1.75rem}
.langs button{font:500 1rem/1 var(--sans);border:0;background:transparent;color:var(--cobalt);padding:.55rem 1.2rem;cursor:pointer}
.langs button[aria-pressed="true"]{background:var(--cobalt);color:#fff}
.title{font-size:clamp(2.25rem,8vw,3.25rem);margin-bottom:1rem}
.pdf{display:inline-block;font-weight:700;text-decoration:none;border-bottom:2px solid var(--haldi);padding-bottom:1px;margin-bottom:.5rem}
.key{display:flex;flex-wrap:wrap;gap:.35rem 1.25rem;font-size:.9rem;color:var(--steel);margin:.25rem 0 1rem}
.src-gesture{box-shadow:inset 0 -.4em 0 var(--haldi-soft);border-bottom:2px solid var(--haldi)}
.src-on_screen{border-bottom:2px solid var(--cobalt)}
.src-told_later{border-bottom:2px dotted var(--cobalt)}
.src-filled_in{border-bottom:2px dashed #A8B0C0;color:var(--steel)}
.ings{list-style:none;padding:0;margin:0}
.ings li{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:.15rem 1rem;padding:.55rem 0;border-bottom:1px solid var(--rule)}
.ings .n{font-weight:500}
.ings .a{text-align:right;margin-left:auto;max-width:100%}
.steps{list-style:none;padding:0;margin:0;counter-reset:st}
.steps>li{counter-increment:st;display:grid;grid-template-columns:2.5rem 1fr;gap:.25rem .75rem;padding:.9rem 0;border-bottom:1px solid var(--rule)}
.steps>li::before{content:counter(st);font:400 1.6rem/1.1 var(--serif);color:var(--cobalt)}
.steps .extra{grid-column:2;font-size:.95rem}
.her{font-family:var(--serif);font-style:italic;color:var(--steel)}
.heat{color:var(--mirchi);font-weight:500}
.cue{color:#2E6B3A}
.note{color:var(--steel)}
.hands{display:grid;grid-template-columns:repeat(auto-fill,minmax(10rem,1fr));gap:1rem}
.hands figure{margin:0}
.hands img{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:10px;display:block}
.hands figcaption{font-size:.9rem;margin-top:.35rem}
.ask{background:var(--haldi-soft);border-left:4px solid var(--haldi);border-radius:0 10px 10px 0;padding:1rem 1.25rem;margin-top:2.25rem}
.ask h3{margin-top:0}
.ask ul{margin:0;padding-left:1.2rem}
footer{border-top:1px solid var(--rule);margin-top:3.5rem;padding-top:1.25rem;font-size:.9rem;color:var(--steel)}
[hidden]{display:none!important}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<main>
<header class="hero">
  <div class="name">Andaaz Se <span lang="hi">अंदाज़ से</span></div>
  <p class="said swap" id="said" lang="hi">इतना सा</p>
  <p class="means swap" id="means">means <u>about ½ teaspoon of salt</u></p>
  <p class="lede">Upload a video of your mom, nani or dadi cooking. You get back a recipe a beginner can follow, in English and in Hindi, with her guesswork turned into amounts and the flame written down at every step.</p>
</header>

<section class="upload" aria-labelledby="up-h">
  <h2 id="up-h">Upload a cooking video</h2>
  <label class="drop" id="drop">
    <input type="file" id="file" accept="video/*">
    <b>Choose a video</b>
    <span class="quiet" id="picked">or drop it here. Up to 20 minutes, from any phone.</span>
  </label>
  <details class="knob">
    <summary>Can't see the flame in the video?</summary>
    <p class="small quiet" style="margin-top:.5rem">Tell us how her stove knob turns, and the heat is read from the knob instead. Saved on this device for next time.</p>
    <label class="small" for="knob">How the knob turns</label>
    <textarea id="knob" rows="2" placeholder="Counter-clockwise: right is off, top-right is low, top is high, left is medium"></textarea>
  </details>
  <button class="go" id="go">Make the recipe</button>
  <p class="msg" id="msg" role="status" aria-live="polite"></p>
  <p class="small quiet">Free to try: up to 10 videos a day across everyone. Videos are deleted after 7 days.</p>
</section>

<section class="progress" id="progress" hidden aria-labelledby="pr-h">
  <h3 id="pr-h">Working on it</h3>
  <ol class="stages" id="stages"></ol>
  <p class="small quiet">A 13-minute video takes about 15 minutes. You can close this page and come back with <a id="keep" href="#">this link</a>.</p>
</section>

<section class="recipe" id="out" hidden></section>

<footer>
  On AWS: the video goes to Amazon S3, a container on AWS Fargate listens with Amazon Transcribe, follows her hands with MediaPipe, and a Strands agent on Amazon Bedrock writes the recipe. This page runs on AWS Lambda.
</footer>
</main>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const params = new URLSearchParams(location.search), key = params.get("key") || "";

// The hero: what she says, and what it means. One slow swap, nothing else moves.
const PAIRS = [["इतना सा", "about ½ teaspoon of salt"], ["थोड़ा सा", "about 1 teaspoon of oil"],
               ["एक मुट्ठी", "a fistful, about ¼ cup"], ["मध्यम आँच", "a medium flame"], ["चुटकी भर", "a pinch of hing"]];
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  let i = 0;
  setInterval(() => {
    i = (i + 1) % PAIRS.length;
    for (const el of [$("said"), $("means")]) el.classList.add("out");
    setTimeout(() => {
      $("said").textContent = PAIRS[i][0];
      $("means").innerHTML = "means <u>" + esc(PAIRS[i][1]) + "</u>";
      for (const el of [$("said"), $("means")]) el.classList.remove("out");
    }, 450);
  }, 3600);
}

// Each language is shown on its own: English never shows Hindi text, Hindi never shows English.
const L = {
  en: {ing: "Ingredients", steps: "Method", tips: "Tips", ask: "Ask her about", hands: "Her hands, when she showed an amount",
       flame: "Flame", watch: "Watch for", filled: "Filled in", pdf: "Download the cookbook (PDF)", levels: {},
       key: {said: "she said it", gesture: "from her hands", on_screen: "seen on video", filled_in: "filled in, ask her"},
       heat: {on_screen: " (seen on video)", filled_in: " (filled in)", told_later: " (she told us later)", said: " (she said)"}},
  hi: {ing: "सामग्री", steps: "विधि", tips: "सुझाव", ask: "उनसे पूछें", hands: "उनके हाथ, जब उन्होंने मात्रा दिखाई",
       flame: "आँच", watch: "ध्यान दें", filled: "अंदाज़ से", pdf: "कुकबुक डाउनलोड करें (पीडीएफ़)",
       levels: {off: "बंद", low: "धीमी", medium: "मध्यम", high: "तेज़"},
       key: {said: "उन्होंने बताया", gesture: "हाथ के इशारे से", on_screen: "वीडियो में दिखा", filled_in: "अंदाज़ से भरा, उनसे पूछें"},
       heat: {on_screen: " (वीडियो में दिखा)", filled_in: " (अंदाज़ से)", told_later: " (बाद में बताया)", said: " (उन्होंने बताया)"}}};
const STAGES = [["preparing", "Preparing the video"], ["listening", "Listening to her words"], ["hands", "Watching her hands"],
  ["stove", "Watching the stove"], ["matching", "Matching words and gestures"], ["writing", "Writing the recipe in English and Hindi"],
  ["cookbook", "Making the cookbook PDFs"]];
const stageOf = s => s.includes("cookbook") ? 6 : s.includes("writing") ? 5 : s.includes("matching") ? 4 : s.includes("stove") ? 3
  : s.includes("hands") ? 2 : s.includes("listening") ? 1 : s.includes("done") ? 7 : 0;
let last = null;

const say = (text, bad) => { $("msg").textContent = text; $("msg").classList.toggle("bad", !!bad); };
const fail = text => { say(text, true); $("go").disabled = false; };
$("knob").value = localStorage.getItem("andaaz-knob") || "";
$("knob").onchange = () => localStorage.setItem("andaaz-knob", $("knob").value);
if ($("knob").value) document.querySelector("details.knob").open = true;

const MB = 1024 * 1024, SHRINK_OVER = 120 * MB, MAX_MINUTES = 20;
function picked() {
  const f = $("file").files[0];
  $("picked").innerHTML = f ? `<span class="picked">${esc(f.name)}</span>, ${Math.round(f.size / MB)} MB` : "or drop it here. Up to 20 minutes, from any phone.";
}
$("file").onchange = picked;
const drop = $("drop");
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", ev => { if (ev.dataTransfer.files.length) { $("file").files = ev.dataTransfer.files; picked(); } });

function minutes(file) {  // the browser reads the length; unknown (0) lets the server decide
  return new Promise(ok => {
    const v = document.createElement("video"), url = URL.createObjectURL(file);
    v.preload = "metadata";
    v.onloadedmetadata = () => { URL.revokeObjectURL(url); ok(isFinite(v.duration) ? v.duration / 60 : 0); };
    v.onerror = () => { URL.revokeObjectURL(url); ok(0); };
    v.src = url;
  });
}
// Big phone videos are shrunk in the browser before upload: 720p is all the pipeline uses, and it uploads
// several times faster. Uses the browser's own video encoder (WebCodecs) through Mediabunny.
async function shrink(file, progress) {
  const M = await import("https://cdn.jsdelivr.net/npm/mediabunny@1/+esm");
  const input = new M.Input({source: new M.BlobSource(file), formats: M.ALL_FORMATS});
  const track = await input.getPrimaryVideoTrack();
  if (!track) throw new Error("no video in this file");
  const landscape = track.displayWidth >= track.displayHeight, side = Math.max(track.displayWidth, track.displayHeight);
  const size = side > 1280 ? (landscape ? {width: 1280} : {height: 1280}) : {};
  const output = new M.Output({format: new M.Mp4OutputFormat({fastStart: "in-memory"}), target: new M.BufferTarget()});
  const conv = await M.Conversion.init({input, output,
    video: {...size, codec: "avc", bitrate: 1500000}, audio: {codec: "aac", bitrate: 96000}});
  if (!conv.isValid) throw new Error("this browser can't convert this video");
  conv.onProgress = progress;
  await conv.execute();
  return new File([output.target.buffer], "video.mp4", {type: "video/mp4"});
}
$("go").onclick = async () => {
  let f = $("file").files[0]; if (!f) return say("Choose a video first.", true);
  $("go").disabled = true;
  const mins = await minutes(f);
  if (mins > MAX_MINUTES) return fail(`This video is ${Math.round(mins)} minutes long. Videos up to ${MAX_MINUTES} minutes are accepted: trim it and try again.`);
  if (f.size > SHRINK_OVER || f.type !== "video/mp4") {
    try {
      const before = f.size;
      f = await shrink(f, p => say(`Making the video smaller before upload: ${Math.round(p * 100)}%`));
      say(`Made smaller: ${Math.round(before / MB)} MB to ${Math.round(f.size / MB)} MB`);
    } catch (e) {  // no WebCodecs here: an mp4 can still go up as it is, if it fits
      if (f.type !== "video/mp4") return fail("This browser can't convert this video. Open the page in Chrome or Edge, or upload an MP4.");
      console.warn("shrink failed, uploading as is:", e);
    }
  }
  say("Uploading...");
  try {
    const res = await fetch("upload" + (key ? "?key=" + encodeURIComponent(key) : ""),
      {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({knob: $("knob").value})});
    const up = await res.json();
    if (!res.ok) return fail(up.error || `Couldn't start the upload (error ${res.status}). Try again in a minute.`);
    const form = new FormData();
    Object.entries(up.fields).forEach(([k, v]) => form.append(k, v));
    form.append("file", f);
    const r = await fetch(up.url, {method: "POST", body: form});
    if (!r.ok) return fail(`Upload failed (error ${r.status}). The video may be over 500 MB: open the page in Chrome or Edge, which make it smaller first.`);
    say("Uploaded.");
    follow(up.id);
  } catch (e) { fail("Upload failed: " + e.message + ". Check your connection and try again."); }
};

function follow(id) {
  const link = new URL(location.href); link.search = "?id=" + id;
  history.replaceState(null, "", link.search + (key ? "&key=" + encodeURIComponent(key) : ""));
  $("keep").href = link.href;
  $("progress").hidden = false;
  poll(id, 0);
}
function stages(n) {
  $("stages").innerHTML = STAGES.map(([, label], i) =>
    `<li class="${i < n ? "done" : i === n ? "now" : ""}"${i === n ? ' aria-current="step"' : ""}>${label}</li>`).join("");
}
async function poll(id, misses) {
  let s;
  try { s = await (await fetch("result/" + id)).json(); }
  catch (e) {  // a dropped connection shouldn't end the wait; give up after about 5 minutes
    if (misses > 60) return fail("Lost contact with the server. Reload this page to check again.");
    say("Reconnecting...");
    return setTimeout(() => poll(id, misses + 1), 5000);
  }
  const state = s.status || "";
  stages(stageOf(state));
  if (state === "failed") return fail("This video couldn't be made into a recipe: " + (s.error || "unknown error") + ".");
  if (state === "done" && s.recipe) {
    $("progress").hidden = true; say(s.note || "");
    last = s; show(navigator.language && navigator.language.startsWith("hi") && s.recipe_hi ? "hi" : "en");
    $("out").scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
    $("go").disabled = false; return;
  }
  say(state.startsWith("waiting") ? "In the queue: starting a worker for your video." : "");
  setTimeout(() => poll(id, 0), 5000);
}

function show(lang) {
  const t = L[lang], r = lang === "hi" && last.recipe_hi ? last.recipe_hi : last.recipe, pdfs = last.pdfs || {};
  const src = s => s && s !== "said" && s !== "her_words" ? `src-${s}` : "";
  let h = `<div class="langs" role="group" aria-label="Language">` + [["en", "English"], ["hi", "हिंदी"]]
    .filter(([l]) => l === "en" || last.recipe_hi)
    .map(([l, name]) => `<button lang="${l}" aria-pressed="${l === lang}" onclick="show('${l}')">${name}</button>`).join("") + "</div>";
  h += `<div lang="${lang}"><h2 class="title">${esc(lang === "hi" ? (r.title_hindi || r.title) : r.title)}</h2>`;
  if (pdfs[lang]) h += `<p><a class="pdf" href="${esc(pdfs[lang])}" target="_blank" rel="noopener">${t.pdf}</a></p>`;
  h += `<h3>${t.ing}</h3><p class="key">` + ["said", "gesture", "on_screen", "filled_in"]
    .map(k => `<span><span class="${src(k)}">${lang === "hi" ? "½ चम्मच" : "½ tsp"}</span> ${t.key[k]}</span>`).join("") + "</p>";
  h += `<ul class="ings">` + (r.ingredients || []).map(i =>
    `<li><span class="n">${esc(i.name)}</span><span class="a"><span class="${src(i.source)}">${esc(i.amount)}</span></span></li>`).join("") + "</ul>";
  h += `<h3>${t.steps}</h3><ol class="steps">`;
  let flame = null;
  for (const s of r.steps || []) {
    let extra = "";
    if (lang === "hi" && s.her_words) extra += `<div class="her">"${esc(s.her_words)}"</div>`;
    if (s.heat && s.heat !== flame) extra += `<div class="heat">${t.flame}: ${esc(t.levels[s.heat] || s.heat)}${t.heat[s.heat_source] || ""}</div>`;
    if (s.heat) flame = s.heat;  // shown when it changes; it stays the same until the next one
    if (s.cue) extra += `<div class="cue">${t.watch}: ${esc(s.cue)}</div>`;
    if (s.filled_note) extra += `<div class="note">${t.filled}: ${esc(s.filled_note)}</div>`;
    h += `<li><span class="${src(s.source)}">${esc(s.instruction)}</span>${extra ? `<div class="extra">${extra}</div>` : ""}</li>`;
  }
  h += "</ol>";
  if (r.tips && r.tips.length) h += `<h3>${t.tips}</h3><ul>` + r.tips.map(x => `<li>${esc(x)}</li>`).join("") + "</ul>";
  const hands = last.hands || [];
  if (hands.length) h += `<h3>${t.hands}</h3><div class="hands">` + hands.map(x =>
    `<figure><img src="${esc(x.image)}" alt="" loading="lazy"><figcaption>${lang === "hi" ? `"${esc(x.phrase)}"` : esc(x.amount)}</figcaption></figure>`).join("") + "</div>";
  if (r.unclear && r.unclear.length) h += `<div class="ask"><h3>${t.ask}</h3><ul>` + r.unclear.map(u => `<li>${esc(u)}</li>`).join("") + "</ul></div>";
  $("out").innerHTML = h + "</div>";
  $("out").hidden = false;
}

const opened = params.get("id");  // a saved link to a video that was already uploaded
if (opened && /^[0-9a-f]{12}$/.test(opened)) follow(opened);
</script></body></html>"""
