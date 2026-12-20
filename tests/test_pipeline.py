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
    assert align.is_cue("तोड़ा") and align.is_cue("तोड़ी")  # Whisper's spelling of थोड़ा / थोड़ी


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
            seen.setdefault("prompt", prompt)  # the recipe prompt, not the translation
            r = structured_output_model(
                title="Ghee carrots", title_hindi="गाजर",
                ingredients=[{"name": "Ghee (घी)", "amount": "about 1/8 tsp", "source": "gesture", "at_seconds": 0.8}],
                steps=[{"instruction": "Add a pinch of ghee.", "her_words": "अब इतना सा घी डालो,", "cue": None, "at_seconds": 0.5}],
                unclear=["How many carrots?"])
            return SimpleNamespace(structured_output=r)

    make_recipe.run(Namespace(out_dir=str(tmp_path), model="x", region=None, temperature=0.2), agent=FakeAgent())
    assert "her hand shows: pinch" in seen["prompt"]
    md = (tmp_path / "recipe.md").read_text(encoding="utf-8")
    assert "Ghee" in md and "from her hands" in md and "Ask her about" in md and "अब इतना सा" not in md
    assert "अब इतना सा" in (tmp_path / "recipe_hi.md").read_text(encoding="utf-8")  # her words: Hindi version only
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

    def list_objects_v2(self, Bucket, Prefix, **kw):
        return {"Contents": [o for o in getattr(self, "listed", []) if o["Key"].startswith(Prefix)]}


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


def test_lambda_open_uploads_have_a_daily_limit_the_key_skips(monkeypatch):
    import datetime
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setenv("UPLOAD_KEY", "gajar")
    monkeypatch.setenv("DAILY_LIMIT", "2")
    fake = FakeLambdaS3()
    now, old = datetime.datetime.now(datetime.timezone.utc), datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    fake.listed = [{"Key": "uploads/old.mp4", "LastModified": old}, {"Key": "uploads/a.mp4", "LastModified": now}]
    monkeypatch.setattr(app, "_s3", fake)
    assert call("POST", "/upload")["statusCode"] == 200                 # 1 today: anyone can upload
    fake.listed.append({"Key": "uploads/b.mp4", "LastModified": now})
    assert call("POST", "/upload")["statusCode"] == 429                 # 2 today: limit reached
    assert call("POST", "/upload", {"key": "wrong"})["statusCode"] == 429
    assert call("POST", "/upload", {"key": "gajar"})["statusCode"] == 200  # the owner's link skips it
    monkeypatch.setenv("DAILY_LIMIT", "0")
    assert call("POST", "/upload")["statusCode"] == 403                 # 0: key required
    assert call("GET", "/")["statusCode"] == 200  # the page itself always loads


def test_lambda_presign_with_real_boto3(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setattr(app, "_s3", None)
    monkeypatch.setattr(app, "uploads_today", lambda bucket: 0)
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
    assert notes[0] == {"t": 5.0, "heat": "medium", "heat_from": "flame", "pan": "ghee melting",
                        "adding": "", "add_how": "", "evidence": "blue flame"}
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
    assert "from 1.0s to 6.0s: low (seen on video, 1 reading)" in prompt  # the setting holds to the end
    assert "[1.0s] ghee melting" in prompt and "[6.0s]" not in prompt  # blank notes are left out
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

def test_transcribe_local_writes_same_files(tmp_path, monkeypatch):
    import types
    import transcribe_local
    monkeypatch.setattr(transcribe_local, "load_audio", lambda path: "samples")
    W = lambda w, s, e, p: types.SimpleNamespace(word=w, start=s, end=e, probability=p)
    segs = [types.SimpleNamespace(text=" घी डालो", words=[W(" घी", 0.5, 0.8, 0.9), W(" डालो", 0.8, 1.2, 0.8)]),
            types.SimpleNamespace(text=" इतना सा नमक", words=[W(" इतना", 2.0, 2.3, 0.7), W(" सा", 2.3, 2.4, 0.7), W(" नमक", 2.4, 2.9, 0.9)])]
    class FakeModel:
        def transcribe(self, audio, **kw):
            assert audio == "samples"  # decoded by ffmpeg first, not by faster-whisper's PyAV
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
    assert seen["options"]["num_ctx"] >= 8192 and seen["options"]["num_thread"] and seen["max_tokens"]  # 4096 cuts the prompt; no cap can loop


# ---------- flame hidden but knob visible; things added without being named ----------

def test_heat_periods_carry_forward_and_ignore_shake():
    import watch_stove
    notes = [{"t": 0, "heat": "unknown"}, {"t": 3, "heat": "medium", "heat_from": "knob"},
             {"t": 6, "heat": "unknown"},                      # hand on the knob: setting holds
             {"t": 9, "heat": "medium", "heat_from": "knob"},
             {"t": 12, "heat": "high", "heat_from": "knob"},   # one shaky misread between two mediums
             {"t": 15, "heat": "medium", "heat_from": "knob"},
             {"t": 18, "heat": "low", "heat_from": "knob"}, {"t": 21, "heat": None}, {"t": 24, "heat": "low"}]
    periods = watch_stove.heat_periods(notes)
    assert [(p["start"], p["end"], p["heat"]) for p in periods] == [(3.0, 18.0, "medium"), (18.0, 24.0, "low")]
    assert periods[0]["from"] == "knob" and periods[0]["readings"] == 3
    assert watch_stove.heat_periods([{"t": 1, "heat": "unknown"}]) == []
    # change points filled by hand, a minute apart: the OFF in between is real, not shake
    sparse = [{"t": 74, "heat": "medium"}, {"t": 452, "heat": "off"}, {"t": 494, "heat": "medium"},
              {"t": 638, "heat": "low"}]
    assert [p["heat"] for p in watch_stove.heat_periods(sparse)] == ["medium", "off", "medium", "low"]


def test_describe_sends_knob_closeups_and_reads_additions(tmp_path):
    import watch_stove
    (tmp_path / "frames").mkdir()
    frames = []
    for t in (3.0, 6.0):
        f, k = f"frames/t_{int(t * 10):06d}.jpg", f"frames/t_{int(t * 10):06d}_knob.jpg"
        (tmp_path / f).write_bytes(b"jpeg")
        (tmp_path / k).write_bytes(b"knob")
        frames.append({"t": t, "file": f, "knob_file": k})
    client = FakeBedrockRuntime(
        '[{"t": 3.0, "heat": "low", "heat_from": "knob", "pan": "ghee", "adding": "none", "add_how": "spoon"},'
        ' {"t": 6.0, "heat": "unknown", "pan": "carrots", "adding": "yellow powder", "add_how": "pinch from fingers"}]')
    notes = watch_stove.describe(frames, tmp_path, client, "m", knob="off = up; high = left; low = down")
    assert notes[0]["heat"] == "low" and notes[0]["heat_from"] == "knob"
    assert notes[0]["adding"] == "" and notes[0]["add_how"] == ""  # "none" means nothing was added
    assert notes[1]["adding"] == "yellow powder" and notes[1]["add_how"] == "pinch from fingers"
    content = client.calls[0]["messages"][0]["content"]
    assert sum(1 for c in content if "image" in c) == 4  # a frame and a knob close-up each
    assert "off = up; high = left; low = down" in content[0]["text"]
    assert "knob" not in watch_stove.describe_prompt().split("Do not guess.")[1]  # no knob text unless asked


@needs_ffmpeg
def test_knob_box_saves_closeups_and_finder_grid(tmp_path):
    import cv2
    import watch_stove
    clip = tmp_path / "clip.mp4"
    make_cook_clip(clip, seconds=4)
    out = tmp_path / "out"
    finder = watch_stove.run(Namespace(video=str(clip), out=str(out), find_knob=True, at=1.0))
    assert finder.name == "knob_finder.jpg" and cv2.imread(str(finder)).shape[:2] == (360, 640)
    watch_stove.run(Namespace(video=str(clip), out=str(out), every=2.0, min_sharp=1.0, describe=False,
                              region=None, model="x", knob_box="600,320,80,80", knob="off = up"))
    data = json.loads((out / "visual.json").read_text(encoding="utf-8"))
    assert data["knob"] == "off = up" and len(data["notes"]) == 2
    crop = cv2.imread(str(out / data["notes"][0]["knob_frame"]))
    assert crop.shape[1] == watch_stove.KNOB_CROP_MIN  # clipped to the picture (40 px wide), then scaled up
    assert {"adding", "add_how", "heat_from"} <= set(data["notes"][0])
    with pytest.raises(SystemExit):
        watch_stove.parse_box("1,2,3")


def test_ollama_vision_speaks_bedrock_shape():
    import base64
    import watch_stove
    sent = {}

    def post(url, payload):
        sent["url"], sent["payload"] = url, payload
        return {"message": {"content": '[{"t": 3.0, "heat": "low"}]'}}

    client = watch_stove.OllamaVision("http://localhost:11434/", post=post)
    resp = client.converse(modelId="qwen2.5vl:7b", inferenceConfig={"temperature": 0.0}, messages=[{
        "role": "user", "content": [{"text": "look"}, {"image": {"format": "jpeg", "source": {"bytes": b"img"}}}]}])
    msg = sent["payload"]["messages"][0]
    assert sent["url"] == "http://localhost:11434/api/chat" and sent["payload"]["model"] == "qwen2.5vl:7b"
    assert msg["images"] == [base64.b64encode(b"img").decode()] and "look" in msg["content"]
    assert "low" in resp["output"]["message"]["content"][0]["text"]


def pinch_frames(t0, t1, n=60):
    pinch = {"handedness": "Right", "score": 0.95, "landmarks": [[0.5, 0.5, 0]] * 21,
             "world": fake_hand(thumb_to_index=0.005)}
    opened = {**pinch, "world": fake_hand()}
    # pinching up to the drop, then the hand opens as it lets go
    return [{"frame": i, "t": i / 10, "hands": [pinch] if t0 <= i / 10 < t1 else [opened] if i / 10 < t1 + 1 else []}
            for i in range(n)]


def test_align_unnamed_addition_reads_hand_amount():
    words, _ = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)  # cue "इतना सा" at 0.8-1.3 s
    visual = {"notes": [{"t": 4.5, "adding": "yellow powder", "add_how": "pinch from fingers"},
                        {"t": 5.5, "adding": "yellow powder"},            # the same pour, next frame
                        {"t": 1.5, "adding": "ghee", "add_how": "spoon"},  # next to "इतना सा": joins that cue
                        {"t": 3.0, "adding": ""}]}
    out = align.align(words, pinch_frames(3.5, 4.6), visual=visual)
    assert len(out["adds"]) == 1 and out["stats"]["unnamed_adds"] == 1
    add = out["adds"][0]
    assert add["looks_like"] == "yellow powder" and add["how"] == "pinch from fingers"
    assert add["gesture"] == "pinch" and "pinch" in add["amount_guess"]  # the open hand after the drop doesn't win
    assert out["cues"][0]["seen_adding"] == "ghee" and out["cues"][0]["seen_how"] == "spoon"
    assert align.align(words, [], visual=None)["adds"] == []


def test_recipe_prompt_has_heat_settings_adds_and_answers(tmp_path):
    aligned = {"segments": [{"start": 0.5, "end": 2.0, "text": "अब घी डालो", "word_ids": [0], "cues": []}],
               "cues": [], "stats": {},
               "adds": [{"t": 135.0, "looks_like": "white powder", "how": "pinch from fingers", "gesture": "pinch",
                         "frames_seen": 6, "words_nearby": "ये डालो", "amount_guess": "a pinch"}]}
    visual = {"source": "bedrock", "knob": "off = up; low = down",
              "notes": [{"t": 10, "heat": "medium", "heat_from": "knob"}, {"t": 70, "heat": "low", "heat_from": "knob"},
                        {"t": 140, "heat": "unknown"}]}
    notes = {"answers": [{"about": "At 2:15 she added a white powder: salt or sugar?", "answer": "namak, ek chutki"},
                         {"about": "How long to stir?", "answer": ""}]}
    prompt = make_recipe.build_prompt(aligned, visual, None, notes)
    assert "from 10.0s to 70.0s: medium (read from the knob, 1 reading)" in prompt
    assert "from 70.0s to 140.0s: low (read from the knob" in prompt and "off = up; low = down" in prompt
    assert "[135.0s, 2:15] looks like white powder, pinch from fingers; her hand shows: pinch" in prompt
    assert 'her words around then: "ये डालो"' in prompt
    assert "A: namak, ek chutki" in prompt and "How long to stir?" not in prompt  # blank answers left out


def test_recipe_writes_notes_for_open_questions_and_keeps_answers(tmp_path):
    words, _ = transcribe_clip.parse_transcribe_json(SAMPLE_TRANSCRIBE)
    (tmp_path / "aligned.json").write_text(json.dumps(align.align(words, []), ensure_ascii=False), encoding="utf-8")
    (tmp_path / "notes.json").write_text(json.dumps({"answers": [
        {"about": "How many carrots?", "answer": "1 kilo"}]}), encoding="utf-8")
    seen = {}

    class FakeAgent:
        def __call__(self, prompt, structured_output_model=None):
            seen.setdefault("prompt", prompt)  # the recipe prompt, not the translation
            return SimpleNamespace(structured_output=structured_output_model(
                title="Halwa",
                ingredients=[{"name": "Carrots", "amount": "1 kg", "source": "told_later"},
                             {"name": "Yellow powder (looks like turmeric)", "amount": "about a pinch",
                              "source": "on_screen", "at_seconds": 135}],
                steps=[{"instruction": "Cook on low.", "her_words": "", "source": "told_later",
                        "heat": "low", "heat_source": "told_later"}],
                unclear=["How many carrots?", "At 2:15 she added a yellow powder: turmeric?"]))

    make_recipe.run(Namespace(out_dir=str(tmp_path), model="x", region=None, temperature=0.2), agent=FakeAgent())
    assert "A: 1 kilo" in seen["prompt"]
    notes = json.loads((tmp_path / "notes.json").read_text(encoding="utf-8"))
    assert notes["answers"] == [{"about": "How many carrots?", "answer": "1 kilo"},
                                {"about": "At 2:15 she added a yellow powder: turmeric?", "answer": ""}]
    md = (tmp_path / "recipe.md").read_text(encoding="utf-8")
    assert "**Carrots**: 1 kg (she told us later)" in md
    assert "(seen on video, not said)" in md
    assert "Cook on low. _(she told us later)_" in md and "Flame: low (she told us later)" in md


def test_lambda_stills_include_unnamed_adds(monkeypatch):
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setattr(app, "_s3", FakeLambdaS3({
        "results/abcdef123456/status.json": {"status": "done"},
        "results/abcdef123456/recipe.json": {"title": "Halwa"},
        "results/abcdef123456/aligned.json": {
            "cues": [{"phrase": "इतना सा", "gesture": "pinch", "amount_guess": "a pinch", "start": 9.0, "still": "cue_0.jpg"}],
            "adds": [{"looks_like": "yellow powder", "gesture": "fist", "amount_guess": "a handful", "t": 4.0,
                      "still": "add_0.jpg"}]},
    }))
    hands = json.loads(call("GET", "/result/abcdef123456")["body"])["hands"]
    assert [h["phrase"] for h in hands] == ["(not said) yellow powder", "इतना सा"]  # in time order
    assert hands[0]["image"].endswith("add_0.jpg?signed")


@needs_ffmpeg
def test_transcribe_local_decodes_audio_with_ffmpeg(tmp_path):
    import numpy as np
    import transcribe_local
    clip = make_clip(tmp_path / "clip.mp4", seconds=2)
    audio = transcribe_local.load_audio(clip)
    assert audio.dtype == np.float32 and abs(len(audio) - 2 * 16000) < 1600
    assert 0.05 < float(np.abs(audio).max()) <= 1.0  # the 440 Hz tone is there, scaled to -1..1


def test_knob_tracker_follows_a_moving_camera():
    """The marked box is found again after the camera moves closer and to the side."""
    import cv2
    import numpy as np
    import watch_stove
    rng = np.random.default_rng(0)
    background = (rng.random((720, 1280, 3)) * 60 + 90).astype(np.uint8)  # textured counter
    patch = np.full((120, 160, 3), 200, np.uint8)
    cv2.circle(patch, (50, 70), 35, (20, 20, 20), -1)                    # the knob
    cv2.rectangle(patch, (30, 62), (85, 78), (230, 230, 230), -1)         # its bar
    cv2.rectangle(patch, (100, 20), (150, 60), (40, 170, 220), -1)        # a label beside it
    ref = background.copy()
    ref[300:420, 500:660] = patch
    tracker = watch_stove.KnobTracker(ref, (500, 300, 160, 120))
    moved = np.roll(background, (37, -55), axis=(0, 1)).copy()
    big = cv2.resize(patch, None, fx=1.3, fy=1.3)                         # camera closer
    moved[150:150 + big.shape[0], 820:820 + big.shape[1]] = big
    (x, y, w, h), score = tracker.find(moved)
    cx, cy = x + w / 2, y + h / 2
    assert abs(cx - (820 + big.shape[1] / 2)) < 25 and abs(cy - (150 + big.shape[0] / 2)) < 25
    assert 1.1 < w / (160 * (1 + 2 * watch_stove.TRACK_PAD)) < 1.5 and score > 0.5
    crop = watch_stove.crop_box(moved, (x, y, w, h))
    assert watch_stove.KNOB_CROP_MIN <= crop.shape[1] <= watch_stove.KNOB_CROP_MAX


def timed_words(text, start=0.0, step=0.4):
    return [{"word": w, "start": round(start + n * step, 2), "end": round(start + n * step + 0.35, 2)}
            for n, w in enumerate(text.split())]


def test_align_prefers_the_amount_she_says():
    words = (timed_words("उसमें तोड़ा सा एक चुटकी जीरा।", 0) + timed_words("थोड़ा सा आदा चम्मच गर्म मसाला,", 10)
             + timed_words("थोड़ी सी हल्डी, थोड़ा एक मिनट तक भूनें।", 20) + timed_words("कडाई में 1 -2 सम्मच तेल", 30))
    cues = align.align(words, [])["cues"]
    assert [c["phrase"] for c in cues] == ["तोड़ा सा", "थोड़ा सा", "थोड़ी सी", "थोड़ा"]  # one cue for "सा एक चुटकी"
    assert cues[0]["said_amount"] == "एक चुटकी" and cues[0]["amount_guess"] == "एक चुटकी (she says)"
    assert cues[1]["said_amount"] == "आदा चम्मच"
    assert "said_amount" not in cues[2]        # "थोड़ी सी हल्दी": the amount is only in her hands
    assert "said_amount" not in cues[3]        # "एक मिनट" is a time, not an amount
    assert align.said_amount(words, *[i for i, w in enumerate(words) if w["word"] == "चुटकी"] * 2) == ("एक चुटकी",
        [i for i, w in enumerate(words) if w["word"] == "चुटकी"][0])
    aligned = align.align(words, [])
    prompt = make_recipe.build_prompt(aligned)
    assert "names the amount herself: 'आदा चम्मच'" in prompt


# ---------- one-command local run and the results page ----------
import make_page  # noqa: E402
import run_local  # noqa: E402


def local_args(video, out, **kw):
    base = dict(video=str(video), out=str(out), stabilize=False, transcribe="local", bucket=None, whisper="medium",
                language="hi",
                vision="none", provider="ollama", model=None, ollama_host="http://localhost:11434", region=None,
                reference=None, knob=None, knob_box=None, knob_at=None, redo=None)
    base.update(kw)
    return Namespace(**base)


def fake_local_steps(out, order):
    def mk(name, files=()):
        def f(ns):
            order.append(name)
            for fn in files:
                (out / fn).write_text("{}", encoding="utf-8")
            if name == "prep":
                Path(ns.out).write_bytes(b"video")
        return f
    return {"prep": mk("prep"), "words_local": mk("words", ["words.json"]), "words_aws": mk("words_aws", ["words.json"]),
            "hands": mk("hands", ["hands.jsonl"]), "stove": mk("stove", ["frames.json"]), "align": mk("align"),
            "recipe": mk("recipe"), "page": mk("page")}


def test_run_local_runs_steps_skips_done_ones_and_explains_missing_model(tmp_path, monkeypatch, capsys):
    video = tmp_path / "halwa.mp4"
    video.write_bytes(b"v")
    out = tmp_path / "out"
    order = []
    monkeypatch.setattr(run_local, "ollama_models", lambda host: ["qwen2.5:3b"])
    run_local.run(local_args(video, out), steps=fake_local_steps(out, order))
    assert order == ["prep", "words", "hands", "stove", "align", "recipe", "page"]
    assert (out / "halwa_steady.mp4").exists()

    order.clear()  # second run: the slow steps are done, only the quick ones run again
    run_local.run(local_args(video, out, redo=["hands"]), steps=fake_local_steps(out, order))
    assert order == ["hands", "align", "recipe", "page"]

    order.clear()  # no local model: recipe is skipped with the command to fix it, the page is still built
    monkeypatch.setattr(run_local, "ollama_models", lambda host: ["llama3:8b"])
    run_local.run(local_args(video, out), steps=fake_local_steps(out, order))
    assert order == ["align", "page"]
    assert "ollama pull qwen2.5:3b" in capsys.readouterr().out
    monkeypatch.setattr(run_local, "ollama_models", lambda host: None)
    assert "isn't running" in run_local.recipe_ready(local_args(video, out))[1]
    assert run_local.has_model(["qwen2.5:7b"], "qwen2.5:7b") and run_local.has_model(["llava:latest"], "llava")


def test_results_page_shows_recipe_sources_hands_heat_and_questions(tmp_path):
    out = tmp_path
    (out / "recipe.json").write_text(json.dumps({
        "title": "Matar kachori", "title_hindi": "मटर की कचौड़ी",
        "ingredients": [{"name": "Cumin", "amount": "a pinch", "source": "said", "at_seconds": 66.0},
                        {"name": "Sugar <b>", "amount": "about 1 tsp", "source": "filled_in", "filled_note": "she didn't say"}],
        "steps": [{"instruction": "Heat oil.", "her_words": "कडाई में तेल डाले", "source": "her_words", "heat": "medium",
                   "heat_source": "on_screen", "at_seconds": 53.9}],
        "unclear": ["How much water for the dough?"]}, ensure_ascii=False), encoding="utf-8")
    (out / "aligned.json").write_text(json.dumps({"cues": [
        {"phrase": "तोड़ा सा", "start": 66.4, "said_amount": "एक चुटकी", "gesture": "unknown"},
        {"phrase": "थोड़ी सी", "start": 195.9, "gesture": "two_hands", "amount_guess": "a size", "frames_seen": 3,
         "agreement": 0.5, "still": "cue_1.jpg"}]}, ensure_ascii=False), encoding="utf-8")
    (out / "visual.json").write_text(json.dumps({"how": "DRAFT", "notes": [
        {"t": 74, "heat": "medium", "heat_from": "knob"}, {"t": 452, "heat": "off", "heat_from": "knob"}]}),
        encoding="utf-8")
    (out / "notes.json").write_text(json.dumps({"answers": [{"about": "How much water for the dough?",
                                                             "answer": "aadha glass"}]}), encoding="utf-8")
    (out / "words.json").write_text(json.dumps([{"word": "आज", "start": 0.0, "end": 0.3}], ensure_ascii=False),
                                    encoding="utf-8")
    html = make_page.build(out, video=str(out / "clip_steady.mp4"))
    assert "Matar kachori" in html and "मटर की कचौड़ी" in html
    assert "Sugar &lt;b&gt;" in html and "<b>Sugar <b>" not in html  # text is escaped
    assert 'class="tag filled"' in html and "she didn&#x27;t say" in html
    assert "she names it: <b>एक चुटकी</b>" in html
    assert "weak reading (3 frames, 50% agree)" in html and "her hands are out of view" in html
    assert 'class="h-medium"' in html and 'class="h-off"' in html and "draft: check before use" in html
    assert "→ aadha glass" in html
    assert 'data-t="66.0"' in html and '<video id="v" src="clip_steady.mp4#t=1"' in html
    empty = make_page.build(tmp_path / "nothing")
    assert "Not written yet" in empty


# ---------- Gemini as the cloud fallback ----------

def test_gemini_provider_builds_agent_and_needs_a_key(tmp_path, monkeypatch):
    import strands
    import strands.models.gemini as gm
    seen = {}

    class FakeGemini:
        def __init__(self, **cfg):
            seen.update(cfg)
    monkeypatch.setattr(gm, "GeminiModel", FakeGemini)
    monkeypatch.setattr(strands, "Agent", lambda **kw: kw)
    agent = make_recipe.make_agent(make_recipe.DEFAULT_GEMINI_MODEL, None, 0.2, "gemini")
    assert isinstance(agent["model"], FakeGemini) and seen["model_id"].startswith("gemini")
    assert seen["params"]["temperature"] == 0.2

    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    args = local_args(tmp_path / "v.mp4", tmp_path, provider="gemini")
    ok, why = run_local.recipe_ready(args)
    assert not ok and "GEMINI_API_KEY" in why and ".env" in why
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert run_local.recipe_ready(args) == (True, "")


def test_load_env_reads_keys_without_overriding(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# keys\nGEMINI_API_KEY="abc123"\nexport OTHER_KEY=x=y\nALREADY=file\n\nnot a line\n', encoding="utf-8")
    for k in ("GEMINI_API_KEY", "OTHER_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALREADY", "shell")
    make_recipe.load_env(env)
    import os
    assert os.environ["GEMINI_API_KEY"] == "abc123" and os.environ["OTHER_KEY"] == "x=y"
    assert os.environ["ALREADY"] == "shell"
    make_recipe.load_env(tmp_path / "missing.env")  # no file: nothing happens


# ---------- Hindi version and the cookbook pages ----------
import re  # noqa: E402
import make_cookbook  # noqa: E402

EN_RECIPE = {
    "title": "Matar Kachori", "title_hindi": "मटर की कचौड़ी",
    "ingredients": [
        {"name": "Green peas", "group": "For the filling", "amount": "1 bowl", "source": "said", "at_seconds": 0.0},
        {"name": "Asafoetida", "group": "For the filling", "amount": "a pinch", "source": "filled_in",
         "filled_note": "typical amount"},
        {"name": "Wheat flour", "group": "For the dough", "amount": "1.5 bowls", "source": "said"}],
    "steps": [
        {"stage": "Make the filling", "instruction": "Heat oil in a kadhai.", "her_words": "कडाई में तेल डाले",
         "heat": "medium", "heat_source": "on_screen", "at_seconds": 53.0, "cue": "Cumin crackles."},
        {"stage": "Make the dough", "instruction": "Knead a firm dough.", "her_words": "", "source": "filled_in"}],
    "tips": ["Fry on medium heat."], "unclear": ["At 2:52, how much water?"]}
HI_TEXT = {
    "title": "मटर की कचौड़ी", "title_hindi": "मटर की कचौड़ी",
    "ingredients": [
        {"name": "हरी मटर", "group": "भरावन के लिए", "amount": "1 कटोरी", "source": "gesture", "at_seconds": 9.0},
        {"name": "हींग", "group": "भरावन के लिए", "amount": "1 चुटकी", "source": "said"},
        {"name": "गेहूँ का आटा", "group": "आटे के लिए", "amount": "डेढ़ कटोरी", "source": "said"}],
    "steps": [
        {"stage": "भरावन बनाएँ", "instruction": "कड़ाही में तेल गरम करें।", "her_words": "बदला हुआ",
         "heat": "high", "cue": "जीरा चटकने लगे।"},
        {"stage": "आटा गूँधें", "instruction": "सख़्त आटा गूँध लें।", "her_words": ""}],
    "tips": ["मध्यम आँच पर तलें।"], "unclear": ["2:52 पर, पानी कितना?"]}


def visible_text(html: str) -> str:
    html = re.sub(r"<style>.*?</style>", " ", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", html)


def test_translate_takes_only_text_from_the_translator():
    en = make_recipe.Recipe(**EN_RECIPE)

    def translator(prompt, structured_output_model=None):
        assert "Matar Kachori" in prompt
        return SimpleNamespace(structured_output=structured_output_model(**HI_TEXT))
    hi = make_recipe.translate(en, translator)
    assert hi.title == "मटर की कचौड़ी" and hi.ingredients[0].name == "हरी मटर" and hi.steps[1].stage == "आटा गूँधें"
    # where things came from, times, heat and her own words stay as in the English recipe
    assert [i.source for i in hi.ingredients] == ["said", "filled_in", "said"] and hi.ingredients[0].at_seconds == 0.0
    assert hi.steps[0].heat == "medium" and hi.steps[0].her_words == "कडाई में तेल डाले"
    assert hi.unclear == ["2:52 पर, पानी कितना?"]
    md = make_recipe.to_markdown(hi, "hi")
    assert "## सामग्री" in md and "आँच: मध्यम" in md and "उनके शब्द" in md and "Ingredients" not in md

    short = dict(HI_TEXT, steps=HI_TEXT["steps"][:1])
    with pytest.raises(ValueError):
        make_recipe.translate(en, lambda p, structured_output_model=None:
                              SimpleNamespace(structured_output=structured_output_model(**short)))


def test_cookbook_pages_keep_each_language_on_its_own(tmp_path):
    hi = make_recipe.translate(make_recipe.Recipe(**EN_RECIPE), lambda p, structured_output_model=None:
                               SimpleNamespace(structured_output=structured_output_model(**HI_TEXT)))
    en_html = make_cookbook.page_html(EN_RECIPE, "en", "cover.jpg")
    hi_html = make_cookbook.page_html(hi.model_dump(), "hi", "cover.jpg")
    en_text, hi_text = visible_text(en_html), visible_text(hi_html)
    assert not re.search(r"[\u0900-\u097F]", en_text), "Hindi script on the English page"
    assert not re.search(r"[A-Za-z]", hi_text), "Latin letters on the Hindi page"
    assert "Matar Kachori" in en_text and "For the filling" in en_text and "Make the dough" in en_text
    assert "Heat: medium" in en_text and "Look for: Cumin crackles." in en_text and "At 2:52, how much water?" in en_text
    assert "†" in en_text and "not said in the video" in en_text  # the filled-in mark and its key
    assert "आँच: मध्यम" in hi_text and "सामग्री" in hi_text and "उनसे पूछ लें" in hi_text
    assert "कडाई में तेल डाले" not in hi_text  # her raw transcript stays on the results page

    out = tmp_path / "clip"
    out.mkdir()
    (out / "recipe.json").write_text(json.dumps(EN_RECIPE, ensure_ascii=False), encoding="utf-8")
    (out / "recipe_hi.json").write_text(hi.model_dump_json(), encoding="utf-8")
    printed = []
    made = make_cookbook.run(Namespace(out_dir=str(out), video=None),
                             printer=lambda html, pdf: printed.append(html.name) or pdf)
    assert printed == ["cookbook_en.html", "cookbook_hi.html"] and [p.name for p in made] == ["cookbook_en.pdf", "cookbook_hi.pdf"]


def test_gemini_vision_answers_like_converse_and_waits_on_rate_limits():
    import watch_stove
    calls, waits = [], []

    class Busy(Exception):
        code = 429

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append((model, len(contents)))
            if len(calls) == 1:
                raise Busy("RESOURCE_EXHAUSTED")
            return SimpleNamespace(text='[{"t": 1.0, "heat": "low"}]')

    vision = watch_stove.GeminiVision(client=SimpleNamespace(models=FakeModels()), sleep=waits.append, fallbacks=[])
    msg = [{"role": "user", "content": [{"text": "frames"}, {"image": {"format": "jpeg", "source": {"bytes": b"\xff\xd8x"}}}]}]
    reply = vision.converse(modelId="gemini-x", messages=msg, inferenceConfig={"temperature": 0.0})
    assert reply["output"]["message"]["content"][0]["text"].startswith('[{"t": 1.0')
    assert calls == [("gemini-x", 2), ("gemini-x", 2)] and waits == [5]

    class Broken(FakeModels):
        def generate_content(self, model, contents, config):
            raise ValueError("bad request")
    with pytest.raises(ValueError):  # a real error is not retried
        watch_stove.GeminiVision(client=SimpleNamespace(models=Broken()), sleep=waits.append).converse("m", msg)


def test_gemini_vision_moves_to_another_model_when_one_stays_busy():
    import watch_stove
    calls = []

    class Busy(Exception):
        code = 503

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(model)
            if model == "lite":
                raise Busy("UNAVAILABLE")
            return SimpleNamespace(text="[]")

    v = watch_stove.GeminiVision(client=SimpleNamespace(models=FakeModels()), retries=1, sleep=lambda s: None,
                                 fallbacks=["flash"])
    msg = [{"role": "user", "content": [{"text": "x"}]}]
    v.converse("lite", msg)
    v.converse("lite", msg)  # the next batch goes straight to the model that answered
    assert calls == ["lite", "lite", "flash", "flash"]


def test_problems_finds_wrong_script_implausible_hands_and_missing_questions():
    r = make_recipe.Recipe(**{
        "title": "Kachori",
        "ingredients": [{"name": "Cumin seeds", "amount": "एक चुटकी", "source": "said"},
                        {"name": "Asafoetida (hing)", "amount": "about 2 to 3 tbsp", "source": "gesture"},
                        {"name": "Water", "amount": "about 1/2 cup", "source": "filled_in"}],
        "steps": [{"instruction": "Fry.", "her_words": "तलो"}],
        "unclear": ["How much hing?"]})
    found = make_recipe.problems(r, "en")
    assert any("ingredient 1 amount has Hindi" in p for p in found)
    assert any("Asafoetida" in p and "makes no sense" in p for p in found)
    assert any(p.startswith("Water (filled_in) has no question") for p in found)
    assert not any("Asafoetida (hing) (gesture) has no question" in p for p in found)  # "hing" is asked about
    hi = make_recipe.Recipe(title="कचौड़ी", ingredients=[{"name": "जीरा", "amount": "1 tsp", "source": "said"}],
                            steps=[{"instruction": "तलें।", "her_words": "fry"}])
    assert make_recipe.problems(hi, "hi") == ["ingredient 1 amount has English (Latin letters): '1 tsp'. Write it in Hindi only."]

    fixed = make_recipe.Recipe(**{**r.model_dump(), "ingredients": [
        {"name": "Cumin seeds", "amount": "a pinch", "source": "said"},
        {"name": "Asafoetida (hing)", "amount": "a pinch", "source": "filled_in"},
        {"name": "Water", "amount": "about 1/2 cup", "source": "filled_in"}],
        "unclear": ["How much hing?", "How much water?"]})
    asked = []

    def agent(prompt, structured_output_model=None):
        asked.append(prompt)
        return SimpleNamespace(structured_output=fixed)
    assert make_recipe.fix_until_clean(r, agent) is fixed and len(asked) == 1 and "एक चुटकी" in asked[0]


def test_times_in_seconds_become_mmss_and_vague_amounts_are_flagged():
    assert make_recipe.times_as_mmss("At 172.0s how much water?") == "At 2:52 how much water?"
    assert make_recipe.times_as_mmss("492.0 सेकंड पर कितना तेल?") == "8:12 पर कितना तेल?"
    assert make_recipe.times_as_mmss("Use 2 cups (salt)") == "Use 2 cups (salt)"  # only times change
    r = make_recipe.Recipe(title="x", ingredients=[{"name": "Haldi", "amount": "a little", "source": "said"},
                                                   {"name": "Peas", "amount": "1 bowl", "source": "said"}],
                           steps=[], unclear=["haldi?"])
    found = make_recipe.problems(r)
    assert len(found) == 1 and found[0].startswith("Haldi: 'a little' is not an amount")


def test_notes_keep_answers_and_drop_stale_questions(tmp_path):
    n = tmp_path / "notes.json"
    make_recipe.update_notes(n, ["Old question?", "Water?"])
    data = json.loads(n.read_text(encoding="utf-8"))
    data["answers"][1]["answer"] = "aadha glass"
    n.write_text(json.dumps(data), encoding="utf-8")
    make_recipe.update_notes(n, ["Water?", "Oil?"])
    got = {a["about"]: a["answer"] for a in json.loads(n.read_text(encoding="utf-8"))["answers"]}
    assert got == {"Water?": "aadha glass", "Oil?": ""}


def test_knob_read_as_off_while_things_go_in_becomes_unknown():
    import watch_stove
    notes = [{"t": 100.0, "heat": "off", "heat_from": "knob", "adding": "", "evidence": "bar flat"},
             {"t": 104.0, "heat": "medium", "heat_from": "knob", "adding": "red powder"},
             {"t": 300.0, "heat": "off", "heat_from": "knob", "adding": ""},           # filling cooling: a real off
             {"t": 400.0, "heat": "off", "heat_from": "flame", "adding": "x"}]        # no flame seen: trust it
    out = watch_stove.no_off_while_cooking([dict(n) for n in notes])
    assert [n["heat"] for n in out] == ["unknown", "medium", "off", "off"]
    assert out[0]["evidence"].startswith("read as off while cooking")
    r = make_recipe.tidy(make_recipe.Recipe(title="x", ingredients=[{"name": "Garlic", "amount": "about 5 cloves (filled in)",
                                                                     "source": "filled_in"}], steps=[]))
    assert r.ingredients[0].amount == "about 5 cloves"


def test_worker_uploads_hindi_recipe_and_cookbook_pdfs(tmp_path):
    s3 = FakeWorkerS3()
    types, seen = {}, {}
    real_upload = s3.upload_file

    def upload_file(Filename, Bucket, Key, ExtraArgs=None):
        types[Key.rsplit("/", 1)[1]] = (ExtraArgs or {}).get("ContentType")
        real_upload(Filename, Bucket, Key, ExtraArgs)
    s3.upload_file = upload_file
    work = tmp_path / "aaaaaaaaaaaa"

    def write(*names):
        def f(ns):
            seen.setdefault("ns", []).append(ns)
            for n in names:
                (work / n).write_text("{}")
        return f
    args = Namespace(bucket="b", region="us-east-1", work=str(tmp_path), model_path="m", bedrock_model="amazon.nova-lite-v1:0",
                     language="auto", stabilize=False)
    steps = {"prep": write(), "transcribe": write(), "hands": write(), "stove": write(), "align": write(),
             "recipe": write("recipe.json", "recipe_hi.json"), "cookbook": write("cookbook_en.pdf", "cookbook_hi.pdf")}
    worker.process("aaaaaaaaaaaa", args, s3, steps=steps)
    assert types["cookbook_en.pdf"] == "application/pdf" and types["cookbook_hi.pdf"] == "application/pdf"
    assert "recipe_hi.json" in types and json.loads(s3.store["results/aaaaaaaaaaaa/status.json"])["status"] == "done"
    prep, transcribe, stove, recipe = seen["ns"][0], seen["ns"][1], seen["ns"][3], seen["ns"][5]
    assert prep.no_stabilize is True and transcribe.language == "auto"
    assert stove.provider == "bedrock" and recipe.provider == "bedrock"

    def no_browser(ns):
        raise SystemExit("Chrome or Edge is needed to print the cookbook PDFs")
    s3b = FakeWorkerS3()
    worker.process("aaaaaaaaaaaa", args, s3b, steps={**steps, "cookbook": no_browser})
    status = json.loads(s3b.store["results/aaaaaaaaaaaa/status.json"])
    assert status["status"] == "done" and "no cookbook PDFs" in status["note"]


def test_transcribe_language_settings():
    import transcribe_clip
    assert transcribe_clip.language_settings("hi") == {"LanguageCode": "hi-IN"}
    assert transcribe_clip.language_settings("hi-IN") == {"LanguageCode": "hi-IN"}
    assert transcribe_clip.language_settings("auto")["IdentifyLanguage"] is True


def test_deploy_saves_settings_in_env_without_touching_other_lines(tmp_path):
    import deploy_aws
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=abc\nANDAAZ_BUCKET=old\n", encoding="utf-8")
    deploy_aws.save_env("ANDAAZ_BUCKET", "andaaz-se-1234", env)
    deploy_aws.save_env("ANDAAZ_UPLOAD_KEY", "k", env)
    assert env.read_text(encoding="utf-8").splitlines() == ["GEMINI_API_KEY=abc", "ANDAAZ_BUCKET=andaaz-se-1234",
                                                             "ANDAAZ_UPLOAD_KEY=k"]
    import zipfile, io
    assert zipfile.ZipFile(io.BytesIO(deploy_aws.code_zip())).namelist() == ["app.py"]


def test_upload_page_shrinks_big_or_non_mp4_videos_first():
    import app
    assert 'accept="video/*"' in app.PAGE and "async function shrink(" in app.PAGE
    assert "f.size > SHRINK_OVER || f.type !== \"video/mp4\"" in app.PAGE


def test_worker_key_mode_and_container_browser_flags(monkeypatch, tmp_path):
    assert worker.upload_id("uploads/27893d7913c9.mp4") == "27893d7913c9"
    assert worker.upload_id("results/27893d7913c9/recipe.json") is None
    assert worker.upload_id("uploads/../x.mp4") is None
    import make_cookbook
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        Path(cmd[-2].split("=", 1)[1]).write_bytes(b"%PDF")
    html = tmp_path / "c.html"
    html.write_text("<p>x</p>")
    monkeypatch.setenv("ANDAAZ_NO_SANDBOX", "1")
    make_cookbook.print_pdf(html, tmp_path / "c.pdf", "chrome", run=fake_run)
    assert "--no-sandbox" in calls[0]
    monkeypatch.delenv("ANDAAZ_NO_SANDBOX")
    make_cookbook.print_pdf(html, tmp_path / "c.pdf", "chrome", run=fake_run)
    assert "--no-sandbox" not in calls[1]


def test_knob_from_the_page_travels_with_the_upload(monkeypatch):
    import base64
    monkeypatch.setenv("BUCKET", "demo-bucket")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setattr(app, "_s3", None)
    monkeypatch.setattr(app, "uploads_today", lambda bucket: 0)
    body = json.dumps({"knob": "right = off,\n top = high; left = medium"})
    event = {"requestContext": {"http": {"method": "POST"}}, "rawPath": "/upload", "queryStringParameters": {},
             "isBase64Encoded": True, "body": base64.b64encode(body.encode()).decode()}
    up = json.loads(app.handler(event, None)["body"])
    assert up["fields"]["x-amz-meta-knob"] == "right = off, top = high; left = medium"
    no_knob = json.loads(call("POST", "/upload")["body"])
    assert "x-amz-meta-knob" not in no_knob["fields"]
    monkeypatch.setattr(app, "_s3", None)

    class S3:
        def head_object(self, Bucket, Key):
            return {"Metadata": {"knob": "right%20%3D%20off"}}
    assert worker.uploaded_knob(S3(), "b", "aaaaaaaaaaaa") == "right = off"


def test_spoons_of_spice_from_hands_and_missing_ingredients_are_flagged():
    r = make_recipe.Recipe(title="x", ingredients=[
        {"name": "asafoetida (hing)", "amount": "about 2-3 spoons", "source": "gesture"},
        {"name": "salt", "amount": "1/2 spoon", "source": "said"},
        {"name": "red chili powder", "amount": "1 spoon", "source": "said"}],
        steps=[{"instruction": "Grind the peas with ginger and green chillies.", "her_words": "", "source": "her_words"}],
        unclear=["hing?"])
    found = " | ".join(make_recipe.problems(r))
    assert "asafoetida (hing): 'about 2-3 spoons' from a hand reading makes no sense" in found
    assert "uses ginger, but it is not in the ingredients" in found
    assert "uses green chilli, but it is not in the ingredients" in found
    assert "salt" not in found
    assert not make_recipe.MANY_SPOONS.search("1/2 spoon") and not make_recipe.MANY_SPOONS.search("1.5 tsp")


def test_knob_box_from_the_model_is_padded_and_checked():
    import watch_stove
    box = watch_stove.parse_knob_box('{"found": true, "box": [600, 700, 700, 850]}', 1280, 720)
    x, y, w, h = box
    assert x < 768 and y < 504 and x + w > 896 and y + h > 612          # padded around 768-896 x 504-612
    assert watch_stove.parse_knob_box('{"found": false}', 1280, 720) is None
    assert watch_stove.parse_knob_box('{"found": true, "box": [0, 0, 0, 0]}', 1280, 720) is None
    assert watch_stove.parse_knob_box('{"found": true, "box": [100, 100, 600, 600]}', 1280, 720) is None  # a burner
    assert watch_stove.parse_knob_box("I can't see it", 1280, 720) is None


def test_auto_knob_saves_a_close_up_where_the_knob_is_found(tmp_path, monkeypatch):
    import numpy as np
    import watch_stove
    (tmp_path / "frames").mkdir()
    frames = [{"t": 1.0, "file": "frames/t_000010.jpg"}, {"t": 2.0, "file": "frames/t_000020.jpg"}]
    monkeypatch.setattr(watch_stove, "frame_at", lambda video, t: np.full((720, 1280, 3), 128, np.uint8))

    class Client:
        def converse(self, modelId, messages, inferenceConfig):
            seen = "found\": true, \"box\": [600, 700, 700, 850]" if len(calls) % 2 == 0 else "found\": false"
            calls.append(modelId)
            return {"output": {"message": {"content": [{"text": "{\"" + seen + "}"}]}}}
    calls = []
    found = watch_stove.auto_knob_crops("v.mp4", frames, tmp_path, Client(), "qwen.qwen3-vl-235b-a22b", "right = off",
                                        workers=1)
    assert found == 1 and calls == ["qwen.qwen3-vl-235b-a22b"] * 2
    assert (tmp_path / frames[0]["knob_file"]).exists() and "knob_file" not in frames[1]
