"""Andaaz Se upload page: one AWS Lambda function behind a function URL.

GET  /             the page
POST /upload       returns a short-lived S3 upload form for one video (uploads/<id>.mp4)
GET  /result/<id>  status.json; once the worker is done, also recipe.json and a link to the
                   still of her hand for each amount cue

Environment variables: BUCKET (required), MAX_MB (default 200), UPLOAD_KEY (optional).
Every upload starts paid Transcribe and Bedrock calls, so set UPLOAD_KEY to any secret word
and share the page as <function url>/?key=<that word>; uploads without it are refused.
Runtime: Python 3.12, handler app.handler. boto3 is already in the Lambda runtime.
"""
import hmac
import json
import os
import re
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
    want = os.environ.get("UPLOAD_KEY", "")
    if not want:
        return True
    got = (event.get("queryStringParameters") or {}).get("key", "")
    return hmac.compare_digest(got.encode(), want.encode())


def handler(event, context):
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "GET"), event.get("rawPath", "/")
    bucket = os.environ["BUCKET"]
    max_bytes = int(float(os.environ.get("MAX_MB", "200")) * 1024 * 1024)

    if method == "GET" and path == "/":
        return respond(200, PAGE, "text/html; charset=utf-8")

    if method == "POST" and path == "/upload":
        if not key_ok(event):
            return respond(403, {"error": "this page needs its access key: open the link you were given"})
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


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Andaaz Se</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#222}
 h1{margin-bottom:0} .sub{color:#666;margin-top:.2rem} .box{border:1px solid #ddd;border-radius:10px;padding:1rem;margin:1rem 0}
 button{padding:.6rem 1rem;border-radius:8px;border:0;background:#c2410c;color:#fff;font-size:1rem;cursor:pointer}
 button:disabled{opacity:.5} .her{color:#555;font-style:italic} .cue{color:#15803d} .tag{font-size:.8rem;color:#c2410c} .fill{font-size:.8rem;color:#6d28d9} .heat{color:#b91c1c}
 .hands{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:.8rem} .hands figure{margin:0}
 .hands img{width:100%;border-radius:8px} .hands figcaption{font-size:.9rem}
 .langs button{background:#fff;color:#c2410c;border:1px solid #c2410c;margin-right:.4rem;padding:.35rem .8rem}
 .langs button.on{background:#c2410c;color:#fff} .pdfs a{margin-right:1rem}
</style></head><body>
<h1>Andaaz Se</h1><p class="sub">Upload a video of an elder cooking in Hindi. Get a recipe a beginner can follow, with her "itna sa" turned into amounts.</p>
<div class="box"><input type="file" id="file" accept="video/*"> <button id="go">Upload</button>
<p><label for="knob">Flame hidden? How does the stove knob turn (optional):</label><br>
<textarea id="knob" rows="2" style="width:100%" placeholder="e.g. counter-clockwise: right = off, top-right = low, top = high, left = medium"></textarea></p>
<p id="msg"></p></div>
<div id="out"></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const key = new URLSearchParams(location.search).get("key") || "";
// Each language is shown on its own: English never shows Hindi text, Hindi never shows English.
const L = {
  en: {ing: "Ingredients", steps: "Steps", tips: "Tips", ask: "Ask her about", hands: "Her hands", flame: "Flame",
       watch: "Watch for", filled: "Filled in", pdf: "Cookbook PDF (English)", levels: {},
       tags: {gesture: '<span class="tag">from her hands</span>', on_screen: '<span class="tag">seen on video, not said</span>',
              told_later: '<span class="tag">she told us later</span>', filled_in: '<span class="fill">filled in, not from her</span>'},
       heat: {on_screen: " (seen on video)", filled_in: " (filled in)", told_later: " (she told us later)", said: " (she said)"}},
  hi: {ing: "सामग्री", steps: "विधि", tips: "सुझाव", ask: "उनसे पूछें", hands: "उनके हाथ", flame: "आँच",
       watch: "ध्यान दें", filled: "अंदाज़ से", pdf: "कुकबुक पीडीएफ़ (हिंदी)",
       levels: {off: "बंद", low: "धीमी", medium: "मध्यम", high: "तेज़"},
       tags: {gesture: '<span class="tag">हाथ के इशारे से</span>', on_screen: '<span class="tag">वीडियो में दिखा, बोला नहीं</span>',
              told_later: '<span class="tag">बाद में बताया</span>', filled_in: '<span class="fill">अंदाज़ से भरा, उनका नहीं</span>'},
       heat: {on_screen: " (वीडियो में दिखा)", filled_in: " (अंदाज़ से)", told_later: " (बाद में बताया)", said: " (उन्होंने बताया)"}}};
let last = null;
const fail = text => { $("msg").textContent = text; $("go").disabled = false; };
$("knob").value = localStorage.getItem("andaaz-knob") || "";  // the same stove next time
$("knob").onchange = () => localStorage.setItem("andaaz-knob", $("knob").value);
// Big phone videos are shrunk in the browser before upload: 720p is all the pipeline uses, and it uploads
// several times faster. Uses the browser's own video encoder (WebCodecs) through Mediabunny.
const MB = 1024 * 1024, SHRINK_OVER = 120 * MB;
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
  let f = $("file").files[0]; if (!f) { $("msg").textContent = "Pick a video first."; return; }
  $("go").disabled = true;
  if (f.size > SHRINK_OVER || f.type !== "video/mp4") {
    try {
      const before = f.size;
      f = await shrink(f, p => { $("msg").textContent = `Making the video smaller before upload... ${Math.round(p * 100)}%`; });
      $("msg").textContent = `Smaller: ${Math.round(before / MB)} MB -> ${Math.round(f.size / MB)} MB`;
    } catch (e) {  // no WebCodecs here: an mp4 can still go up as it is, if it fits
      if (f.type !== "video/mp4") return fail("This browser can't convert this video; try Chrome or Edge, or upload an mp4.");
      console.warn("shrink failed, uploading as is:", e);
    }
  }
  $("go").disabled = true; $("msg").textContent = "Uploading...";
  try {
    const res = await fetch("upload?key=" + encodeURIComponent(key),
      {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({knob: $("knob").value})});
    const up = await res.json();
    if (!res.ok) return fail(up.error || "Could not start the upload (" + res.status + ").");
    const form = new FormData();
    Object.entries(up.fields).forEach(([k, v]) => form.append(k, v));
    form.append("file", f);
    const r = await fetch(up.url, {method: "POST", body: form});
    if (!r.ok) return fail("Upload failed (" + r.status + "). The video may be too big: try Chrome or Edge, which shrink it first.");
    poll(up.id, 0);
  } catch (e) { fail("Upload failed: " + e.message); }
};
async function poll(id, misses) {
  let s;
  try { s = await (await fetch("result/" + id)).json(); }
  catch (e) {  // a dropped connection shouldn't end the wait; give up after about 5 minutes
    if (misses > 60) return fail("Lost contact with the server. Reload to check again.");
    $("msg").textContent = "Reconnecting...";
    return setTimeout(() => poll(id, misses + 1), 5000);
  }
  $("msg").textContent = "Status: " + s.status + (s.error ? " - " + s.error : "");
  if (s.status === "done" && s.recipe) { last = s; return show("en"); }
  if (s.status !== "failed") setTimeout(() => poll(id, 0), 5000); else $("go").disabled = false;
}
function show(lang) {
  const t = L[lang], r = lang === "hi" && last.recipe_hi ? last.recipe_hi : last.recipe, pdfs = last.pdfs || {};
  $("go").disabled = false;
  let h = '<div class="langs">' + [["en", "English"], ["hi", "हिंदी"]].filter(([l]) => l === "en" || last.recipe_hi)
    .map(([l, name]) => `<button class="${l === lang ? "on" : ""}" onclick="show('${l}')">${name}</button>`).join("") + "</div>";
  h += `<div class="box" lang="${lang}"><h2>${esc(lang === "hi" ? (r.title_hindi || r.title) : r.title)}</h2>`;
  if (pdfs[lang]) h += `<p class="pdfs"><a href="${esc(pdfs[lang])}" target="_blank">${t.pdf}</a></p>`;
  h += `<h3>${t.ing}</h3><ul>`;
  for (const i of r.ingredients || []) h += `<li><b>${esc(i.name)}</b>: ${esc(i.amount)} ${t.tags[i.source] || ""}</li>`;
  h += `</ul><h3>${t.steps}</h3><ol>`;
  for (const s of r.steps || []) h += `<li>${esc(s.instruction)}${s.source !== "her_words" && t.tags[s.source] ? " " + t.tags[s.source] : ""}`
    + (lang === "hi" && s.her_words ? `<br><span class="her">"${esc(s.her_words)}"</span>` : "")
    + (s.heat ? `<br><span class="heat">${t.flame}: ${esc(t.levels[s.heat] || s.heat)}${t.heat[s.heat_source] || ""}</span>` : "")
    + (s.cue ? `<br><span class="cue">${t.watch}: ${esc(s.cue)}</span>` : "")
    + (s.filled_note ? `<br><span class="fill">${t.filled}: ${esc(s.filled_note)}</span>` : "") + "</li>";
  h += "</ol>";
  if (r.tips && r.tips.length) h += `<h3>${t.tips}</h3><ul>` + r.tips.map(x => `<li>${esc(x)}</li>`).join("") + "</ul>";
  const hands = last.hands || [];
  if (hands.length) h += `<h3>${t.hands}</h3><div class="hands">` + hands.map(x =>
    `<figure><img src="${esc(x.image)}" alt=""><figcaption>${lang === "hi" ? `"${esc(x.phrase)}"` : esc(x.amount)}</figcaption></figure>`).join("") + "</div>";
  if (r.unclear && r.unclear.length) h += `<h3>${t.ask}</h3><ul>` + r.unclear.map(u => `<li>${esc(u)}</li>`).join("") + "</ul>";
  $("out").innerHTML = h + "</div>";
}
</script></body></html>"""
