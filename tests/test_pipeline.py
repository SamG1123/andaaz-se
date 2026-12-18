"""Offline tests: no AWS account and no hand model needed.

Run from the project folder:  python -m pytest -q tests
"""
import io
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hand_landmarks  # noqa: E402
import transcribe_clip  # noqa: E402

SAMPLE_TRANSCRIBE = {
    "jobName": "andaaz-test",
    "results": {
        "transcripts": [{"transcript": "अब इतना सा घी डालो, फिर गाजर।"}],
        "items": [
            {"type": "pronunciation", "start_time": "0.50", "end_time": "0.80",
             "alternatives": [{"content": "अब", "confidence": "0.99"}]},
            {"type": "pronunciation", "start_time": "0.80", "end_time": "1.10",
             "alternatives": [{"content": "इतना", "confidence": "0.95"}]},
            {"type": "pronunciation", "start_time": "1.10", "end_time": "1.30",
             "alternatives": [{"content": "सा", "confidence": "0.90"}]},
            {"type": "pronunciation", "start_time": "1.30", "end_time": "1.60",
             "alternatives": [{"content": "घी", "confidence": "0.97"}]},
            {"type": "pronunciation", "start_time": "1.60", "end_time": "2.00",
             "alternatives": [{"content": "डालो", "confidence": "0.93"}]},
            {"type": "punctuation", "alternatives": [{"content": ","}]},
            {"type": "pronunciation", "start_time": "2.20", "end_time": "2.40",
             "alternatives": [{"content": "फिर", "confidence": "0.98"}]},
            {"type": "pronunciation", "start_time": "2.40", "end_time": "2.90",
             "alternatives": [{"content": "गाजर", "confidence": "0.96"}]},
            {"type": "punctuation", "alternatives": [{"content": "।"}]},
        ],
    },
    "status": "COMPLETED",
}

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_clip(path: Path, seconds: int = 2, fps: int = 15) -> Path:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps}:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                   check=True)
    return path


def test_parse_words_and_punctuation():
    words, text = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)
    assert [w["word"] for w in words] == ["अब", "इतना", "सा", "घी", "डालो", "फिर", "गाजर"]
    assert words[1]["start"] == 0.8 and words[1]["end"] == 1.1
    assert words[4]["punct"] == "," and words[6]["punct"] == "।"
    assert text.startswith("अब इतना सा")


class FakeS3:
    def __init__(self):
        self.uploads = []

    def upload_file(self, filename, bucket, key):
        assert Path(filename).exists()
        self.uploads.append((bucket, key))

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(json.dumps(SAMPLE_TRANSCRIBE, ensure_ascii=False).encode())}


class FakeTranscribe:
    def __init__(self):
        self.job = None
        self.polls = 0

    def start_transcription_job(self, **job):
        self.job = job

    def get_transcription_job(self, TranscriptionJobName):
        self.polls += 1
        state = "IN_PROGRESS" if self.polls < 2 else "COMPLETED"
        return {"TranscriptionJob": {"TranscriptionJobStatus": state}}


@needs_ffmpeg
def test_transcribe_flow_with_fake_aws(tmp_path):
    clip = make_clip(tmp_path / "halwa test.mp4")
    s3, tr = FakeS3(), FakeTranscribe()
    args = Namespace(video=str(clip), bucket="demo-bucket", region="ap-south-1", language="hi-IN",
                     prefix="andaaz-se", out=str(tmp_path / "out"), speakers=0, no_extract=False,
                     poll=0.01, timeout=10)
    out = transcribe_clip.run(args, s3=s3, transcribe=tr)
    assert tr.job["LanguageCode"] == "hi-IN"
    assert tr.job["MediaFormat"] == "flac"
    assert tr.job["Media"]["MediaFileUri"].startswith("s3://demo-bucket/andaaz-se/input/halwa-test-")
    assert " " not in tr.job["TranscriptionJobName"]
    assert s3.uploads[0][1].endswith(".flac")
    words = json.loads((out / "words.json").read_text(encoding="utf-8"))
    assert words[0]["word"] == "अब"
    assert (out / "transcript.txt").read_text(encoding="utf-8").strip()


def fake_result(n_hands):
    pt = SimpleNamespace(x=0.5, y=0.5, z=0.0)
    return SimpleNamespace(
        hand_landmarks=[[pt] * 21 for _ in range(n_hands)],
        handedness=[[SimpleNamespace(category_name="Right", score=0.9)] for _ in range(n_hands)],
        hand_world_landmarks=[[pt] * 21 for _ in range(n_hands)],
    )


class FakeLandmarker:
    """Stands in for MediaPipe's HandLandmarker; reports one hand on every other call."""

    def __init__(self):
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, image, t_ms):
        self.timestamps.append(t_ms)
        return fake_result(1 if len(self.timestamps) % 2 else 0)

    def close(self):
        self.closed = True


@needs_ffmpeg
def test_hand_landmarks_flow_with_fake_model(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4", seconds=2, fps=15)
    lm = FakeLandmarker()
    args = Namespace(video=str(clip), model="unused", out=str(tmp_path / "out"), stride=2,
                     num_hands=2, min_conf=0.5, preview=True)
    # Uses the real detect(), so MediaPipe's Image wrapper and result conversion are exercised.
    out = hand_landmarks.run(args, landmarker=lm)
    rows = [json.loads(l) for l in (out / "hands.jsonl").read_text().splitlines()]
    assert len(rows) == 15  # 30 frames, every 2nd
    assert lm.timestamps == sorted(set(lm.timestamps))  # strictly increasing
    assert rows[0]["hands"][0]["handedness"] == "Right"
    assert len(rows[0]["hands"][0]["landmarks"]) == 21
    assert rows[1]["hands"] == []
    summary = json.loads((out / "hands_summary.json").read_text())
    assert summary["frames_with_hands"] == 8
    assert summary["spans_with_hands"]
    assert (out / "hands_preview.mp4").stat().st_size > 0
    assert lm.closed


def test_spans_merge():
    rows = [{"t": 0.0, "hands": [1]}, {"t": 0.1, "hands": [1]}, {"t": 0.2, "hands": []},
            {"t": 2.0, "hands": [1]}]
    assert hand_landmarks.spans_with_hands(rows, gap=0.5) == [[0.0, 0.1], [2.0, 2.0]]


# ---------- day 2: gestures and alignment ----------
import align  # noqa: E402
import gestures  # noqa: E402
import make_recipe  # noqa: E402


def fake_hand(ext=(1.9, 1.9, 1.9, 1.9), thumb_to_index=None):
    """21 world points: wrist at 0, knuckles 8 cm up, tips at ext x knuckle distance."""
    pts = [[0.0, 0.0, 0.0] for _ in range(21)]
    xs = {5: -0.03, 9: -0.01, 13: 0.01, 17: 0.03}
    for (k, t), e in zip(gestures.FINGERS, ext):
        x = xs[k]
        pts[k] = [x, -0.08, 0.0]
        d = (x ** 2 + 0.08 ** 2) ** 0.5 * e
        pts[t] = [x * e, -((d ** 2 - (x * e) ** 2) ** 0.5), 0.0]
    pts[4] = [-0.08, -0.05, 0.0]  # thumb out to the side
    if thumb_to_index is not None:
        ix = pts[8]
        pts[4] = [ix[0] - thumb_to_index, ix[1], ix[2]]
    return pts


@pytest.mark.parametrize("hand,expected", [
    (fake_hand(thumb_to_index=0.005), "pinch"),
    (fake_hand(ext=(1.0, 1.0, 1.0, 1.0)), "fist"),
    (fake_hand(), "open_palm"),
    (fake_hand(ext=(1.4, 1.45, 1.4, 1.35)), "cupped_palm"),
    (fake_hand(ext=(1.9, 1.1, 1.1, 1.1), thumb_to_index=0.03), "small_gap"),
])
def test_classify_hand(hand, expected):
    assert gestures.classify_hand(hand)[0] == expected


def test_two_hands_apart():
    h = lambda x, world=None: {"score": 0.9, "landmarks": [[x, 0.5, 0]] + [[0, 0, 0]] * 20,
                               "world": world or fake_hand()}
    assert gestures.classify_frame([h(0.2), h(0.7)])[0] == "two_hands"
    # one hand stirring (gripping a spoon), the other holding the pan: not a size
    grip = fake_hand(ext=(1.0, 1.0, 1.0, 1.0))
    assert gestures.classify_frame([h(0.2, grip), h(0.7, grip)])[0] != "two_hands"
    # one hand pinching while the other rests open: the pinch wins
    pinch = fake_hand(thumb_to_index=0.005)
    assert gestures.classify_frame([h(0.2), {**h(0.7, pinch), "score": 0.99}])[0] == "pinch"


def test_align_finds_cue_and_gesture():
    words, _ = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)
    pinch = {"handedness": "Right", "score": 0.95, "landmarks": [[0.5, 0.5, 0]] * 21,
             "world": fake_hand(thumb_to_index=0.005)}
    frames = [{"frame": i, "t": i / 10, "hands": [pinch] if 7 <= i <= 16 else []} for i in range(30)]
    out = align.align(words, frames, debug=True)
    assert len(out["cues"]) == 1
    cue = out["cues"][0]
    assert cue["phrase"] == "इतना सा"
    assert cue["gesture"] == "pinch" and cue["agreement"] == 1.0
    assert "pinch" in cue["amount_guess"]
    assert len(out["segments"]) == 1 and out["segments"][0]["cues"] == [0]
    assert "_i" not in words[0]


def test_align_no_hands_is_unknown():
    words, _ = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)
    out = align.align(words, [{"frame": 0, "t": 0.0, "hands": []}])
    assert out["cues"][0]["gesture"] == "unknown"


def test_cue_words_with_nukta():
    assert align.is_cue("थोड़ा") and align.is_cue("थोडा") and align.is_cue("ज़रा,") and not align.is_cue("घी")
    assert align.is_cue("\u0925\u094b\u095c\u093e")  # थोड़ा with ड़ as one character (U+095C)
    assert align.is_cue("\u095b\u0930\u093e")  # ज़रा with ज़ as one character (U+095B)


# ---------- day 3: recipe agent (no Bedrock call) ----------
def test_recipe_with_fake_agent(tmp_path):
    words, _ = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)
    pinch = {"handedness": "Right", "score": 0.95, "landmarks": [[0.5, 0.5, 0]] * 21,
             "world": fake_hand(thumb_to_index=0.005)}
    frames = [{"frame": i, "t": i / 10, "hands": [pinch]} for i in range(30)]
    (tmp_path / "aligned.json").write_text(json.dumps(align.align(words, frames), ensure_ascii=False), encoding="utf-8")
    seen = {}

    class FakeAgent:
        def __call__(self, prompt, structured_output_model=None):
            seen["prompt"] = prompt
            r = structured_output_model(
                title="Ghee carrots", title_hindi="गाजर",
                ingredients=[{"name": "Ghee (घी)", "amount": "about 1/8 tsp", "source": "gesture", "at_seconds": 0.8}],
                steps=[{"instruction": "Add a pinch of ghee.", "her_words": "अब इतना सा घी डालो,", "cue": None, "at_seconds": 0.5}],
                unclear=["How many carrots?"])
            return SimpleNamespace(structured_output=r)

    make_recipe.run(Namespace(out_dir=str(tmp_path), model="x", region=None, temperature=0.2), agent=FakeAgent())
    assert "her hand shows: pinch" in seen["prompt"]
    md = (tmp_path / "recipe.md").read_text(encoding="utf-8")
    assert "Ghee" in md and "from her hands" in md and "अब इतना सा" in md and "Ask her about" in md
    assert json.loads((tmp_path / "recipe.json").read_text(encoding="utf-8"))["title"] == "Ghee carrots"


def test_amount_tool_text():
    assert "pinch" in make_recipe.amount_for_gesture("pinch", "salt")


def test_strands_tool_spec():
    strands = pytest.importorskip("strands")
    t = strands.tool(make_recipe.amount_for_gesture)
    assert t.tool_name == "amount_for_gesture"
    assert "gesture" in json.dumps(t.tool_spec)


# ---------- day 3: upload page Lambda and worker ----------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lambda"))
import app  # noqa: E402
import worker  # noqa: E402


class FakeLambdaS3:
    def __init__(self, objects=None):
        self.objects = objects or {}

    def generate_presigned_post(self, Bucket, Key, Fields, Conditions, ExpiresIn):
        assert ["content-length-range", 1, 200 * 1024 * 1024] in Conditions
        return {"url": f"https://{Bucket}.s3.amazonaws.com/", "fields": {"key": Key, **Fields}}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise Exception("An error occurred (NoSuchKey)")
        return {"Body": io.BytesIO(json.dumps(self.objects[Key]).encode())}

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://{Params['Bucket']}.s3.amazonaws.com/{Params['Key']}?signed"


def call(method, path, query=None):
    return app.handler({"requestContext": {"http": {"method": method}}, "rawPath": path,
                        "queryStringParameters": query}, None)


def test_lambda_routes(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setattr(app, "_s3", FakeLambdaS3({
        "results/abcdef123456/status.json": {"status": "done"},
        "results/abcdef123456/recipe.json": {"title": "Halwa"},
    }))
    page = call("GET", "/")
    assert page["statusCode"] == 200 and "<title>Andaaz Se</title>" in page["body"]
    up = json.loads(call("POST", "/upload")["body"])
    assert len(up["id"]) == 12 and up["fields"]["key"] == f"uploads/{up['id']}.mp4"
    waiting = json.loads(call("GET", f"/result/{up['id']}")["body"])
    assert waiting["status"].startswith("waiting")
    done = json.loads(call("GET", "/result/abcdef123456")["body"])
    assert done["recipe"]["title"] == "Halwa"
    assert call("GET", "/result/../../etc")["statusCode"] == 404


def test_lambda_returns_hand_stills(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setattr(app, "_s3", FakeLambdaS3({
        "results/abcdef123456/status.json": {"status": "done"},
        "results/abcdef123456/recipe.json": {"title": "Halwa"},
        "results/abcdef123456/aligned.json": {"cues": [
            {"phrase": "इतना सा", "gesture": "pinch", "amount_guess": "a pinch", "start": 1.0, "still": "cue_0.jpg"},
            {"phrase": "थोड़ा", "gesture": "unknown", "amount_guess": "unclear", "start": 3.0}]},
    }))
    done = json.loads(call("GET", "/result/abcdef123456")["body"])
    assert len(done["hands"]) == 1
    assert done["hands"][0]["image"].endswith("results/abcdef123456/cue_0.jpg?signed")
    assert done["hands"][0]["phrase"] == "इतना सा"


def test_lambda_upload_key(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setenv("UPLOAD_KEY", "gajar")
    monkeypatch.setattr(app, "_s3", FakeLambdaS3())
    assert call("POST", "/upload")["statusCode"] == 403
    assert call("POST", "/upload", {"key": "wrong"})["statusCode"] == 403
    assert call("POST", "/upload", {"key": "gajar"})["statusCode"] == 200
    assert call("GET", "/")["statusCode"] == 200  # the page itself always loads


def test_lambda_presign_with_real_boto3(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setattr(app, "_s3", None)
    up = json.loads(call("POST", "/upload")["body"])
    assert "policy" in up["fields"] and up["fields"]["Content-Type"] == "video/mp4"
    monkeypatch.setattr(app, "_s3", None)


class FakeWorkerS3:
    def __init__(self):
        self.store = {"uploads/aaaaaaaaaaaa.mp4": b"x", "uploads/bbbbbbbbbbbb.mp4": b"x",
                      "results/bbbbbbbbbbbb/status.json": b"{}"}

    def get_paginator(self, name):
        store = self.store
        return SimpleNamespace(paginate=lambda **kw: [{"Contents": [{"Key": k} for k in store if k.startswith(kw["Prefix"])]}])

    def head_object(self, Bucket, Key):
        if Key not in self.store:
            raise Exception("404")

    def put_object(self, Bucket, Key, Body, ContentType):
        self.store[Key] = Body

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.store[Key])

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None):
        self.store[Key] = Path(Filename).read_bytes()


def test_worker_runs_steps_in_order(tmp_path):
    s3 = FakeWorkerS3()
    assert worker.pending_uploads(s3, "b") == ["aaaaaaaaaaaa"]
    order = []

    def step(name, write=None):
        def f(ns):
            order.append(name)
            if write:
                (tmp_path / "aaaaaaaaaaaa" / write).write_text("{}")
        return f

    args = Namespace(bucket="b", region=None, work=str(tmp_path), model_path="m", bedrock_model="x")
    worker.process("aaaaaaaaaaaa", args, s3, steps={"prep": step("p"), "transcribe": step("t"), "hands": step("h"),
                                                     "stove": step("s"), "align": step("a"),
                                                     "recipe": step("r", "recipe.json")})
    assert order == ["p", "t", "h", "s", "a", "r"]
    assert json.loads(s3.store["results/aaaaaaaaaaaa/status.json"])["status"] == "done"
    assert "results/aaaaaaaaaaaa/recipe.json" in s3.store


def test_worker_marks_failure(tmp_path):
    s3 = FakeWorkerS3()

    def boom(ns):
        raise RuntimeError("Transcribe said no")

    args = Namespace(bucket="b", region=None, work=str(tmp_path), model_path="m", bedrock_model="x")
    worker.process("aaaaaaaaaaaa", args, s3, steps={"prep": lambda ns: None, "transcribe": boom, "hands": None,
                                                     "stove": None, "align": None, "recipe": None})
    st = json.loads(s3.store["results/aaaaaaaaaaaa/status.json"])
    assert st["status"] == "failed" and "Transcribe said no" in st["error"]


def test_worker_survives_sys_exit_in_a_step(tmp_path):
    """transcribe_clip and others call sys.exit on errors; the worker must mark it and keep going."""
    s3 = FakeWorkerS3()

    def exits(ns):
        sys.exit("Transcribe job failed: bad audio")

    args = Namespace(bucket="b", region=None, work=str(tmp_path), model_path="m", bedrock_model="x")
    worker.process("aaaaaaaaaaaa", args, s3, steps={"prep": lambda ns: None, "transcribe": exits, "hands": None,
                                                     "stove": None, "align": None, "recipe": None})
    st = json.loads(s3.store["results/aaaaaaaaaaaa/status.json"])
    assert st["status"] == "failed" and "bad audio" in st["error"]


def test_worker_ctrl_c_marks_failed_and_stops(tmp_path):
    s3 = FakeWorkerS3()

    def interrupted(ns):
        raise KeyboardInterrupt

    args = Namespace(bucket="b", region=None, work=str(tmp_path), model_path="m", bedrock_model="x")
    with pytest.raises(KeyboardInterrupt):
        worker.process("aaaaaaaaaaaa", args, s3, steps={"prep": interrupted, "transcribe": None, "hands": None,
                                                         "stove": None, "align": None, "recipe": None})
    assert json.loads(s3.store["results/aaaaaaaaaaaa/status.json"])["status"] == "failed"


# ---------- own recording: shaky camera, flame level, filled-in gaps ----------


def make_cook_clip(path, seconds=4, noise=False):
    src = "testsrc2=size=640x360:rate=15" if not noise else "nullsrc=size=640x360:rate=15"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{src}:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)


@needs_ffmpeg
def test_prep_video_steadies_and_scales(tmp_path):
    import prep_video
    clip = tmp_path / "clip.mp4"
    make_cook_clip(clip)
    out = prep_video.run(Namespace(video=str(clip), out=None, width=320, no_stabilize=False))
    assert out.name == "clip_steady.mp4" and out.exists()
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "320"
    assert "deshake" in prep_video.build_filter(True, 1280)
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=r_frame_rate,avg_frame_rate", "-of", "csv=p=0", str(out)],
                          capture_output=True, text=True, check=True).stdout.strip().split(",")
    assert rate == ["30/1", "30/1"]  # constant frame rate, so frame numbers map to real seconds
    assert "deshake" not in prep_video.build_filter(False, 1280)


@needs_ffmpeg
def test_prep_video_scales_portrait_by_long_side(tmp_path):
    import prep_video
    clip = tmp_path / "portrait.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=15:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
    out = prep_video.run(Namespace(video=str(clip), out=None, width=320, no_stabilize=True))
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout.strip()
    assert size == "180,320"


def test_default_out_folder_shared_by_all_scripts():
    assert hand_landmarks.default_out(Path("data/my_halwa_steady.mp4")) == Path("out/my_halwa")
    assert hand_landmarks.default_out(Path("data/my_halwa.mp4")) == Path("out/my_halwa")


@needs_ffmpeg
def test_watch_stove_picks_sharp_frames_and_writes_blank_notes(tmp_path):
    import watch_stove
    clip = tmp_path / "clip.mp4"
    make_cook_clip(clip, seconds=6)
    path = watch_stove.run(Namespace(video=str(clip), out=str(tmp_path / "out"), every=2.0, min_sharp=1.0,
                                     describe=False, region=None, model="x"))
    data = json.loads(path.read_text())
    assert data["source"] == "you" and len(data["notes"]) == 3
    assert all(n["heat"] is None for n in data["notes"])
    assert all((tmp_path / "out" / n["frame"]).exists() for n in data["notes"])
    # a second run keeps what you filled in
    data["notes"][0]["heat"] = "low"
    path.write_text(json.dumps(data))
    watch_stove.run(Namespace(video=str(clip), out=str(tmp_path / "out"), every=2.0, min_sharp=1.0,
                              describe=False, region=None, model="x"))
    assert json.loads(path.read_text())["notes"][0]["heat"] == "low"


@needs_ffmpeg
def test_watch_stove_skips_blurry_frames(tmp_path):
    import watch_stove
    clip = tmp_path / "flat.mp4"
    make_cook_clip(clip, seconds=3, noise=True)  # a flat grey picture has no edges at all
    path = watch_stove.run(Namespace(video=str(clip), out=str(tmp_path / "o"), every=1.0, min_sharp=5.0,
                                     describe=False, region=None, model="x"))
    assert json.loads(path.read_text())["notes"] == []


class FakeBedrockRuntime:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"output": {"message": {"content": [{"text": self.reply}]}}}


def test_watch_stove_describe_parses_and_fills_gaps(tmp_path):
    import watch_stove
    (tmp_path / "frames").mkdir()
    frames = []
    for t in (5.0, 10.0):
        f = f"frames/t_{int(t):05d}.jpg"
        (tmp_path / f).write_bytes(b"jpeg")
        frames.append({"t": t, "file": f})
    client = FakeBedrockRuntime('Sure: [{"t": 5.0, "heat": "Medium", "pan": "ghee melting", "evidence": "blue flame"}]')
    notes = watch_stove.describe(frames, tmp_path, client, "m")
    assert notes[0] == {"t": 5.0, "heat": "medium", "pan": "ghee melting", "evidence": "blue flame"}
    assert notes[1]["heat"] == "unknown"  # the model skipped this frame
    content = client.calls[0]["messages"][0]["content"]
    assert sum(1 for c in content if "image" in c) == 2
    assert watch_stove.parse_json_array("no json here") == []
    # a model that writes "10s" or nonsense for t must not crash the run
    client = FakeBedrockRuntime('[{"t": "10s", "heat": "low"}, {"t": "later", "heat": "high"}]')
    notes = watch_stove.describe(frames, tmp_path, client, "m")
    assert notes[1]["heat"] == "low" and notes[0]["heat"] == "unknown"


def test_recipe_uses_visual_notes_and_marks_filled_in(tmp_path):
    import make_recipe
    aligned = {"segments": [{"start": 0.5, "end": 2.0, "text": "अब घी डालो", "word_ids": [0], "cues": []}],
               "cues": [], "stats": {}}
    visual = {"source": "you", "notes": [{"t": 1.0, "heat": "low", "pan": "ghee melting"},
                                         {"t": 6.0, "heat": None, "pan": ""}]}
    prompt = make_recipe.build_prompt(aligned, visual, "Cook carrots for 10 minutes.")
    assert "[1.0s] flame: low, pan: ghee melting" in prompt
    assert "6.0s" not in prompt  # blank notes are left out
    assert "she did not say these" in prompt and "Cook carrots for 10 minutes." in prompt

    r = make_recipe.Recipe(title="Halwa", ingredients=[
        make_recipe.Ingredient(name="Sugar", amount="about 1/2 cup", source="filled_in",
                               filled_note="she didn't say; usual for 1 kg carrots")],
        steps=[make_recipe.Step(instruction="Melt ghee.", her_words="अब घी डालो", heat="low", heat_source="on_screen"),
               make_recipe.Step(instruction="Stir every 2 minutes.", her_words="", source="filled_in",
                                filled_note="she skipped this; from the reference recipe")])
    md = make_recipe.to_markdown(r)
    assert "(filled in, not from her): she didn't say" in md
    assert "Flame: low (seen on video)" in md
    assert "2. Stir every 2 minutes. _(filled in, not from her)_" in md
    assert "She says: \"\"" not in md  # no empty quote for a step she never spoke


# --- local fallback (AWS unavailable) ---

def test_transcribe_local_writes_same_files(tmp_path):
    import types
    import transcribe_local
    W = lambda w, s, e, p: types.SimpleNamespace(word=w, start=s, end=e, probability=p)
    segs = [types.SimpleNamespace(text=" घी डालो", words=[W(" घी", 0.5, 0.8, 0.9), W(" डालो", 0.8, 1.2, 0.8)]),
            types.SimpleNamespace(text=" इतना सा नमक", words=[W(" इतना", 2.0, 2.3, 0.7), W(" सा", 2.3, 2.4, 0.7), W(" नमक", 2.4, 2.9, 0.9)])]
    class FakeModel:
        def transcribe(self, path, **kw):
            assert kw["language"] == "hi" and kw["word_timestamps"]
            return iter(segs), None
    args = Namespace(video=str(tmp_path / "clip.mp4"), out=str(tmp_path / "o"), model="medium")
    out = transcribe_local.run(args, model=FakeModel())
    words = json.loads((out / "words.json").read_text(encoding="utf-8"))
    assert [w["word"] for w in words] == ["घी", "डालो", "इतना", "सा", "नमक"]
    assert words[2]["start"] == 2.0 and set(words[0]) == {"word", "start", "end", "confidence"}
    assert "इतना सा नमक" in (out / "transcript.txt").read_text(encoding="utf-8")


def test_make_recipe_ollama_provider_builds_local_agent(monkeypatch):
    import make_recipe
    seen = {}
    pytest.importorskip("ollama")  # Strands' Ollama model needs the optional ollama package
    import strands.models.ollama as om
    class FakeOllama:
        def __init__(self, host=None, **cfg):
            seen["host"] = host
            seen.update(cfg)
    monkeypatch.setattr(om, "OllamaModel", FakeOllama)
    import strands
    monkeypatch.setattr(strands, "Agent", lambda **kw: kw)
    agent = make_recipe.make_agent("qwen2.5:7b", None, 0.2, "ollama", "http://localhost:11434")
    assert isinstance(agent["model"], FakeOllama) and seen["model_id"] == "qwen2.5:7b"
