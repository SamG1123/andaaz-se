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
        form = s3().generate_presigned_post(
            Bucket=bucket, Key=f"uploads/{vid}.mp4",
            Fields={"Content-Type": "video/mp4"},
            Conditions=[{"Content-Type": "video/mp4"}, ["content-length-range", 1, max_bytes]],
            ExpiresIn=600,
        )
        return respond(200, {"id": vid, "url": form["url"], "fields": form["fields"]})

    m = re.fullmatch(r"/result/([0-9a-f]{12})", path)
    if method == "GET" and m:
        vid = m.group(1)
        status = read_json(f"results/{vid}/status.json") or {"id": vid, "status": "waiting for the worker"}
        if status.get("status") == "done":
            status["recipe"] = read_json(f"results/{vid}/recipe.json")
            status["hands"] = hand_stills(bucket, vid)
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
</style></head><body>
<h1>Andaaz Se</h1><p class="sub">Upload a video of an elder cooking in Hindi. Get a recipe a beginner can follow, with her "itna sa" turned into amounts.</p>
<div class="box"><input type="file" id="file" accept="video/mp4"> <button id="go">Upload</button>
<p id="msg"></p></div>
<div id="out"></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const key = new URLSearchParams(location.search).get("key") || "";
const TAGS = {gesture: '<span class="tag">from her hands</span>', on_screen: '<span class="tag">seen on video, not said</span>',
  told_later: '<span class="tag">she told us later</span>', filled_in: '<span class="fill">filled in, not from her</span>'};
const HEAT = {on_screen: " (seen on video)", filled_in: " (filled in)", told_later: " (she told us later)", said: " (she said)"};
const fail = text => { $("msg").textContent = text; $("go").disabled = false; };
$("go").onclick = async () => {
  const f = $("file").files[0]; if (!f) { $("msg").textContent = "Pick an mp4 first."; return; }
  $("go").disabled = true; $("msg").textContent = "Uploading...";
  try {
    const res = await fetch("upload?key=" + encodeURIComponent(key), {method: "POST"});
    const up = await res.json();
    if (!res.ok) return fail(up.error || "Could not start the upload (" + res.status + ").");
    const form = new FormData();
    Object.entries(up.fields).forEach(([k, v]) => form.append(k, v));
    form.append("file", f);
    const r = await fetch(up.url, {method: "POST", body: form});
    if (!r.ok) return fail("Upload failed (" + r.status + "). Is the file under the size limit?");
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
  if (s.status === "done" && s.recipe) return show(s.recipe, s.hands || []);
  if (s.status !== "failed") setTimeout(() => poll(id, 0), 5000); else $("go").disabled = false;
}
function show(r, hands) {
  $("go").disabled = false;
  let h = `<div class="box"><h2>${esc(r.title)} ${r.title_hindi ? "(" + esc(r.title_hindi) + ")" : ""}</h2><h3>Ingredients</h3><ul>`;
  for (const i of r.ingredients || []) h += `<li><b>${esc(i.name)}</b>: ${esc(i.amount)} ${TAGS[i.source] || ""}</li>`;
  h += "</ul><h3>Steps</h3><ol>";
  for (const s of r.steps || []) h += `<li>${esc(s.instruction)}${s.source !== "her_words" && TAGS[s.source] ? " " + TAGS[s.source] : ""}`
    + (s.her_words ? `<br><span class="her">"${esc(s.her_words)}"</span>` : "")
    + (s.heat ? `<br><span class="heat">Flame: ${esc(s.heat)}${HEAT[s.heat_source] || ""}</span>` : "")
    + (s.cue ? `<br><span class="cue">Watch for: ${esc(s.cue)}</span>` : "")
    + (s.filled_note ? `<br><span class="fill">Filled in: ${esc(s.filled_note)}</span>` : "") + "</li>";
  h += "</ol>";
  if (hands.length) h += '<h3>Her hands</h3><div class="hands">' + hands.map(x =>
    `<figure><img src="${esc(x.image)}" alt="${esc(x.gesture)}"><figcaption>"${esc(x.phrase)}": ${esc(x.amount)}</figcaption></figure>`).join("") + "</div>";
  if (r.unclear && r.unclear.length) h += "<h3>Ask her about</h3><ul>" + r.unclear.map(u => `<li>${esc(u)}</li>`).join("") + "</ul>";
  $("out").innerHTML = h + "</div>";
}
</script></body></html>"""
