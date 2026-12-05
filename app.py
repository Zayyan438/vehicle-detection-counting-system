"""YOLO Object Detection Web App.

One simple web page with two ways to test YOLOv8n detection:
  1. LIVE CAMERA - the browser camera (laptop webcam or phone camera)
     sends frames to /detect, and the page draws the green boxes itself.
  2. UPLOAD - upload a video or a photo, the server processes it and
     shows the result video / photo with green boxes and the counts.

Detection style: a plain GREEN box around every detected object, with
the object's NAME written above the box. Pretrained YOLOv8n, conf 0.25.
Vehicle boxes are merged across classes (IoU >= 0.45, highest
confidence kept) so one vehicle is not counted twice as car + truck.

In uploaded VIDEOS, vehicles are also COUNTED: each vehicle gets a
BLUE box with its name, YOLO tracking (ByteTrack) gives it one ID, and
it is counted once, permanently, when it passes CLOSE to the camera
and crosses the counting line drawn across the near part of the frame.
The moment a vehicle is counted, its box turns GREEN, so an already
counted vehicle is visibly marked and is never counted again. The
running total ("Vehicles passed: N") is written on the result
video and the final total is shown on the result page. Uploaded
videos only keep road-relevant classes (person, bicycle, car,
motorcycle, bus, truck): off-road classes like train, boat or
airplane are dropped completely, so they can never show up as
false boxes on an empty road.
"""

import os
import subprocess
import threading
import time
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request, url_for
from ultralytics import YOLO

# Fully offline at run time: the model is the bundled local file and
# Ultralytics' settings/analytics sync is switched off, so after the
# one-time pip install the app never needs the internet.
try:
    from ultralytics import settings as _yolo_settings
    _yolo_settings.update({"sync": False})
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "yolov8n.pt")
OUTPUT_DIR = os.path.join(BASE, "static", "outputs")
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

CONF = 0.25
IOU_MERGE = 0.45
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}
COUNTED_VEHICLES = {"car", "bus", "truck", "motorcycle"}
# In uploaded VIDEOS only these road-relevant classes are kept at all.
# Every other COCO class (train, boat, airplane, ...) is dropped
# completely from the video pipeline: it is never drawn, never tracked
# and never counted, so an empty road can no longer be boxed as a
# "train" and a real truck cannot be double-labelled as one either.
# (Photo upload and the live camera still detect every class.)
VIDEO_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus",
                 "truck"}
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)        # BGR: vehicle boxes in uploaded videos
YELLOW = (0, 255, 255)    # BGR: the counting line
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
LINE_Y_FRAC = 0.75        # counting line in the NEAR part of the frame:
                          # a vehicle is counted when it passes CLOSE to
                          # the camera (crosses this low line), not while
                          # it is still far away. Counting is permanent:
                          # each track ID is counted once and can never
                          # be counted again, even if its box jitters
                          # back and forth around the line.

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB uploads

model = YOLO(MODEL_PATH)
NAMES = model.names
_model_lock = threading.Lock()


# ---------------------------------------------------------------- detection

def _iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def detect(frame):
    """Run YOLO on one frame. Returns a list of dicts:
    {label, conf, x1, y1, x2, y2} with pixel coordinates.
    Vehicle boxes are merged across classes (the v2 fix)."""
    with _model_lock:
        res = model.predict(frame, conf=CONF, verbose=False)[0]
    vehicles = []
    others = []
    for box in res.boxes:
        label = NAMES[int(box.cls[0])]
        item = {
            "label": label,
            "conf": round(float(box.conf[0]), 2),
            "x1": int(box.xyxy[0][0]),
            "y1": int(box.xyxy[0][1]),
            "x2": int(box.xyxy[0][2]),
            "y2": int(box.xyxy[0][3]),
        }
        if label in VEHICLES:
            vehicles.append(item)
        else:
            others.append(item)
    # Merge vehicle boxes across classes: keep the highest-confidence
    # box whenever two vehicle boxes overlap with IoU >= 0.45.
    vehicles.sort(key=lambda d: -d["conf"])
    kept = []
    for v in vehicles:
        box_v = (v["x1"], v["y1"], v["x2"], v["y2"])
        if all(_iou(box_v, (k["x1"], k["y1"], k["x2"], k["y2"])) < IOU_MERGE
               for k in kept):
            kept.append(v)
    return others + kept


def draw_boxes(frame, dets):
    """Draw a plain green box + the object name above each box."""
    h, w = frame.shape[:2]
    thickness = max(2, w // 500)
    font_scale = max(0.55, w / 1400.0)
    for d in dets:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, thickness)
        label = d["label"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        ty = y1 - th - 8
        if ty < 0:
            ty = y1 + 4
        cv2.rectangle(frame, (x1, ty), (x1 + tw + 8, ty + th + 8), GREEN, -1)
        cv2.putText(frame, label, (x1 + 4, ty + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, BLACK, thickness)
    return frame


def count_by_label(dets):
    counts = {}
    for d in dets:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return counts


# ---------------------------------------------------------------- pages

CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: Arial, Helvetica, sans-serif;
       background: #f2f4f7; color: #1c2733; }
.wrap { max-width: 860px; margin: 0 auto; padding: 16px; }
h1 { font-size: 26px; margin: 10px 0 4px; text-align: center; }
.sub { text-align: center; color: #5a6a7a; margin: 0 0 20px; font-size: 15px; }
.card { background: #ffffff; border: 1px solid #d8dee5; border-radius: 12px;
        padding: 20px; margin-bottom: 18px; }
.card h2 { margin: 0 0 8px; font-size: 20px; }
.card p { margin: 0 0 14px; color: #44536a; font-size: 15px; line-height: 1.45; }
.btn { display: block; width: 100%; padding: 16px; font-size: 18px;
       font-weight: bold; text-align: center; color: #ffffff;
       background: #1f7a33; border: none; border-radius: 10px;
       cursor: pointer; text-decoration: none; }
.btn:active { background: #17602a; }
.btn.secondary { background: #33506e; }
input[type=file] { display: block; width: 100%; font-size: 16px;
       padding: 12px 0; }
.stage { position: relative; width: 100%; background: #000;
         border-radius: 10px; overflow: hidden; }
.stage video { display: block; width: 100%; height: auto; }
.stage canvas { position: absolute; left: 0; top: 0; width: 100%;
         height: 100%; pointer-events: none; }
.status { margin-top: 12px; font-size: 16px; min-height: 22px; }
.counts { margin-top: 6px; font-size: 16px; font-weight: bold; color: #1f7a33; }
table { width: 100%; border-collapse: collapse; font-size: 16px; }
td, th { border-bottom: 1px solid #e2e7ee; padding: 9px 6px; text-align: left; }
.result-media { width: 100%; border-radius: 10px; background: #000; }
.row { display: flex; gap: 12px; flex-wrap: wrap; }
.row .btn { flex: 1 1 180px; }
.small { font-size: 13px; color: #71808f; text-align: center; margin-top: 14px; }
"""

HOME_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLO Object Detection</title>
<style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <h1>YOLO Object Detection</h1>
  <p class="sub">Find people, cars, buses, trucks and more, live or from a file.</p>

  <div class="card">
    <h2>1. Live Camera Test</h2>
    <p>Use your laptop webcam or your phone camera. The live picture stays
       on this page and every detected object gets a green box with its name.</p>
    <a class="btn" href="/live">Open Live Camera</a>
  </div>

  <div class="card">
    <h2>2. Upload Video or Photo</h2>
    <p>Choose a video (mp4, avi, mov) or a photo (jpg, png) from this
       device. You will get the result back on the page, with boxes drawn
       and the counts of everything found. In a video, vehicles get blue
       boxes and each passing vehicle is counted once.</p>
    <form method="post" action="/upload" enctype="multipart/form-data">
      <input type="file" name="file" accept="video/*,image/*,.mkv" required>
      <button class="btn secondary" type="submit">Upload and Detect</button>
    </form>
  </div>

  <p class="small">Model: YOLOv8n &nbsp;|&nbsp; Green box = detected object</p>
</div>
</body>
</html>
"""

LIVE_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Camera - YOLO Object Detection</title>
<style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <h1>Live Camera Test</h1>
  <p class="sub">Detections appear as green boxes with names, live on the picture.</p>

  <div class="card">
    <div class="stage">
      <video id="cam" autoplay playsinline muted></video>
      <canvas id="overlay"></canvas>
    </div>
    <div class="status" id="status">Camera is off. Press Start Camera.</div>
    <div class="counts" id="counts"></div>
    <div class="row" style="margin-top:14px;">
      <button class="btn" id="startBtn" type="button">Start Camera</button>
      <button class="btn secondary" id="stopBtn" type="button">Stop Camera</button>
    </div>
  </div>

  <a class="btn secondary" href="/">Back to Home</a>
</div>

<script>
var video = document.getElementById('cam');
var canvas = document.getElementById('overlay');
var ctx = canvas.getContext('2d');
var statusEl = document.getElementById('status');
var countsEl = document.getElementById('counts');
var stream = null;
var running = false;
var captureCanvas = document.createElement('canvas');

function setStatus(msg) { statusEl.textContent = msg; }

function drawBoxes(boxes) {
  if (video.videoWidth === 0) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Math.max(2, canvas.width / 400);
  ctx.font = 'bold ' + Math.max(16, canvas.width / 38) + 'px Arial';
  ctx.textBaseline = 'bottom';
  boxes.forEach(function (b) {
    var x1 = b.x1 * canvas.width, y1 = b.y1 * canvas.height;
    var x2 = b.x2 * canvas.width, y2 = b.y2 * canvas.height;
    ctx.strokeStyle = '#00ff00';
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    var tw = ctx.measureText(b.label).width;
    var th = Math.max(18, canvas.width / 38) + 6;
    var ty = y1 < th ? y1 + th : y1;
    ctx.fillStyle = '#00ff00';
    ctx.fillRect(x1, ty - th, tw + 10, th);
    ctx.fillStyle = '#000000';
    ctx.fillText(b.label, x1 + 5, ty - 3);
  });
}

function showCounts(counts) {
  var parts = [];
  for (var k in counts) parts.push(k + ': ' + counts[k]);
  countsEl.textContent = parts.length ? ('Found now: ' + parts.join(', ')) : '';
}

function sendFrame() {
  if (!running) return;
  if (video.videoWidth === 0) { setTimeout(sendFrame, 400); return; }
  var scale = Math.min(1, 640 / video.videoWidth);
  captureCanvas.width = Math.round(video.videoWidth * scale);
  captureCanvas.height = Math.round(video.videoHeight * scale);
  var cctx = captureCanvas.getContext('2d');
  cctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  captureCanvas.toBlob(function (blob) {
    if (!blob) { setTimeout(sendFrame, 400); return; }
    var form = new FormData();
    form.append('frame', blob, 'frame.jpg');
    fetch('/detect', { method: 'POST', body: form })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.boxes) { drawBoxes(data.boxes); showCounts(data.counts || {}); }
        if (running) setTimeout(sendFrame, 250);
      })
      .catch(function () { if (running) setTimeout(sendFrame, 800); });
  }, 'image/jpeg', 0.75);
}

document.getElementById('startBtn').addEventListener('click', function () {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('This browser cannot open the camera here. On a phone, the ' +
      'browser may block the camera on this type of address. ' +
      'The Upload option on the home page will still work.');
    return;
  }
  navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment' }, audio: false
    })
    .then(function (s) {
      stream = s;
      video.srcObject = s;
      running = true;
      setStatus('Camera is on. Detection is running...');
      sendFrame();
    })
    .catch(function () {
      setStatus('Camera could not be started. Please allow the camera ' +
        'permission and try again, or use the Upload option on the home page.');
    });
});

document.getElementById('stopBtn').addEventListener('click', function () {
  running = false;
  if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  showCounts({});
  setStatus('Camera is off. Press Start Camera.');
});
</script>
</body>
</html>
"""

RESULT_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Result - YOLO Object Detection</title>
<style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <h1>Detection Result</h1>
  <p class="sub">{{ filename }}</p>

  <div class="card">
    {% if is_video %}
    <video class="result-media" src="{{ media_url }}" controls playsinline></video>
    {% else %}
    <img class="result-media" src="{{ media_url }}" alt="Detection result">
    {% endif %}
  </div>

  <div class="card">
    <h2>What was found</h2>
    {% if counts %}
    <table>
      <tr><th>Object</th><th>Count</th></tr>
      {% for label, n in counts %}
      <tr><td>{{ label }}</td><td>{{ n }}</td></tr>
      {% endfor %}
    </table>
    {% else %}
    <p>No objects were detected in this file.</p>
    {% endif %}
    {% if is_video %}
    <p style="margin-top:12px; font-size:19px;"><strong>Total vehicles
       passed: {{ total_vehicles }}</strong></p>
    <p>Vehicles get blue boxes and are tracked with one ID each. A vehicle
       is counted once, when it crosses the yellow counting line, and its
       box then turns green to show it has already been counted. The
       running total is written on the result video itself.</p>
    <p style="margin-top:12px;">Frames checked by the model: {{ frames_processed }}
       &nbsp;|&nbsp; Total frames in the video: {{ total_frames }}</p>
    <p>The table above adds up the boxes found in every checked frame, so
       one vehicle that stays on screen appears once per checked frame
       in the table. The "Total vehicles passed" number is different: it
       counts each passing vehicle only once.</p>
    {% endif %}
  </div>

  <a class="btn" href="/">Test Another File</a>
</div>
</body>
</html>
"""

ERROR_PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Error - YOLO Object Detection</title>
<style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <h1>Something went wrong</h1>
  <div class="card"><p>{{ message }}</p></div>
  <a class="btn" href="/">Back to Home</a>
</div>
</body>
</html>
"""


def render(page, **kw):
    kw.setdefault("css", CSS)
    return render_template_string(page, **kw)


# ---------------------------------------------------------------- routes

@app.route("/")
def home():
    return render(HOME_PAGE)


@app.route("/live")
def live():
    return render(LIVE_PAGE)


@app.route("/detect", methods=["POST"])
def detect_route():
    """Receive one frame from the browser camera, return boxes as JSON.
    Coordinates are normalized (0 to 1) so the page can draw them at
    any screen size."""
    f = request.files.get("frame") or request.files.get("file")
    if f is None:
        return jsonify({"error": "no frame received", "boxes": []}), 400
    data = np.frombuffer(f.read(), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "could not read frame", "boxes": []}), 400
    h, w = frame.shape[:2]
    if w > 960:  # keep detection fast, normalized boxes stay correct
        scale = 960.0 / w
        frame = cv2.resize(frame, (960, int(h * scale)))
        h, w = frame.shape[:2]
    dets = detect(frame)
    boxes = [{
        "label": d["label"],
        "conf": d["conf"],
        "x1": round(d["x1"] / w, 4),
        "y1": round(d["y1"] / h, 4),
        "x2": round(d["x2"] / w, 4),
        "y2": round(d["y2"] / h, 4),
    } for d in dets]
    return jsonify({"boxes": boxes, "counts": count_by_label(dets)})


def _unique_name(ext):
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6] + ext


def _to_web_mp4(src_path, dst_path):
    """Re-encode an OpenCV-written mp4 to H.264 so it plays in phone
    and laptop browsers. Uses the ffmpeg that comes with the
    imageio-ffmpeg package. Returns True on success."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    try:
        r = subprocess.run(
            [ffmpeg, "-y", "-i", src_path, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
             dst_path],
            capture_output=True, timeout=3600)
        return (r.returncode == 0 and os.path.exists(dst_path)
                and os.path.getsize(dst_path) > 0)
    except Exception:
        return False


def process_image(in_path, out_path):
    frame = cv2.imread(in_path)
    if frame is None:
        raise ValueError("could not read the image file")
    dets = detect(frame)
    draw_boxes(frame, dets)
    cv2.imwrite(out_path, frame)
    return count_by_label(dets)


def draw_vehicle_boxes(frame, dets, counted_ids=None):
    """Draw a box + name (and track ID) on each vehicle in a video.

    A vehicle that has NOT been counted yet gets a BLUE box. Once it
    has been counted (its track ID is in counted_ids) its box turns
    GREEN, so it is visibly marked as already counted."""
    h, w = frame.shape[:2]
    thickness = max(2, w // 500)
    font_scale = max(0.55, w / 1400.0)
    for d in dets:
        counted = counted_ids is not None and d.get("id") in counted_ids
        color = GREEN if counted else BLUE
        text_color = BLACK if counted else WHITE
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = d["label"]
        if d.get("id") is not None:
            label = "%s %d" % (label, d["id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        ty = y1 - th - 8
        if ty < 0:
            ty = y1 + 4
        cv2.rectangle(frame, (x1, ty), (x1 + tw + 8, ty + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, ty + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color,
                    thickness)
    return frame


def draw_counter(frame, total, line_y):
    """Draw the counting line and the running total on a video frame."""
    h, w = frame.shape[:2]
    cv2.line(frame, (0, line_y), (w, line_y), YELLOW,
             max(2, w // 400))
    text = "Vehicles passed: %d" % total
    font_scale = max(0.8, w / 900.0)
    thickness = max(2, w // 500)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                     font_scale, thickness)
    pad = 10
    x0, y0 = 8, 8
    cv2.rectangle(frame, (x0, y0), (x0 + tw + 2 * pad,
                                    y0 + th + base + 2 * pad), BLACK, -1)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + th),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, WHITE, thickness)
    return frame


def process_video(in_path, out_path):
    """Process an uploaded video WITH vehicle counting.

    Vehicles are tracked with YOLO track mode (ByteTrack) so each one
    keeps a single ID. A vehicle is counted ONCE, when the centre of
    its box crosses the counting line. Vehicles get blue boxes, other
    objects keep green boxes. Only road-relevant classes are kept in
    videos (see VIDEO_CLASSES): off-road classes such as train, boat
    or airplane are dropped completely and can never appear as false
    boxes. Returns (counts, frames_processed, total_frames,
    total_vehicles_passed)."""
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise ValueError("could not open the video file")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = int(h * LINE_Y_FRAC)
    raw_path = out_path + ".raw.mp4"
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise ValueError("could not create the result video")
    # A fresh model instance per video, so track IDs start clean and
    # no lock is shared with the live/photo detection model.
    tmodel = YOLO(MODEL_PATH)
    counts = {}
    frames_processed = 0
    total_frames = 0
    total_passed = 0
    counted_ids = set()
    prev_side = {}  # track id -> -1 (above the line) or +1 (below it)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1
        frames_processed += 1
        res = tmodel.track(frame, persist=True, tracker="bytetrack.yaml",
                           conf=CONF, verbose=False)[0]
        vehicles = []
        others = []
        ids = res.boxes.id
        for i, box in enumerate(res.boxes):
            label = NAMES[int(box.cls[0])]
            item = {
                "label": label,
                "conf": round(float(box.conf[0]), 2),
                "x1": int(box.xyxy[0][0]),
                "y1": int(box.xyxy[0][1]),
                "x2": int(box.xyxy[0][2]),
                "y2": int(box.xyxy[0][3]),
                "id": (int(ids[i]) if ids is not None else None),
            }
            if label not in VIDEO_CLASSES:
                # Off-road class (train, boat, airplane, ...): drop it
                # completely so it can never be drawn or counted.
                continue
            if label in VEHICLES:
                vehicles.append(item)
            else:
                others.append(item)
        # v2 merge thinking: if two vehicle boxes overlap heavily in
        # the same frame they are one vehicle seen as two classes;
        # keep only the highest-confidence one (drawing and counting).
        vehicles.sort(key=lambda d: -d["conf"])
        kept = []
        for v in vehicles:
            box_v = (v["x1"], v["y1"], v["x2"], v["y2"])
            if all(_iou(box_v, (k["x1"], k["y1"], k["x2"], k["y2"]))
                   < IOU_MERGE for k in kept):
                kept.append(v)
        # Counting: a tracked vehicle counts once when its centre
        # crosses the line (side changes between frames).
        for v in kept:
            if v["label"] not in COUNTED_VEHICLES or v["id"] is None:
                continue
            cy = (v["y1"] + v["y2"]) / 2.0
            side = 1 if cy > line_y else -1
            old = prev_side.get(v["id"])
            if old is not None and old != side \
                    and v["id"] not in counted_ids:
                counted_ids.add(v["id"])
                total_passed += 1
            prev_side[v["id"]] = side
        for label, n in count_by_label(others + kept).items():
            counts[label] = counts.get(label, 0) + n
        draw_counter(frame, total_passed, line_y)
        draw_boxes(frame, others)
        draw_vehicle_boxes(frame, kept, counted_ids)
        writer.write(frame)
    cap.release()
    writer.release()
    if not _to_web_mp4(raw_path, out_path):
        os.replace(raw_path, out_path)  # fallback: keep the mp4v file
    else:
        os.remove(raw_path)
    return counts, frames_processed, total_frames, total_passed


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if f is None or f.filename == "":
        return render(ERROR_PAGE,
                      message="No file was chosen. Please go back and "
                              "select a video or a photo.")
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
        return render(ERROR_PAGE,
                      message="This file type is not supported. Please use "
                              "mp4, avi or mov for video, and jpg or png "
                              "for a photo.")
    in_path = os.path.join(UPLOAD_DIR, _unique_name(ext))
    f.save(in_path)
    try:
        if ext in IMAGE_EXTS:
            out_name = _unique_name(".jpg")
            out_path = os.path.join(OUTPUT_DIR, out_name)
            counts = process_image(in_path, out_path)
            return render(RESULT_PAGE, filename=f.filename, is_video=False,
                          media_url=url_for("static",
                                            filename="outputs/" + out_name),
                          counts=sorted(counts.items()))
        out_name = _unique_name(".mp4")
        out_path = os.path.join(OUTPUT_DIR, out_name)
        counts, frames_processed, total_frames, total_vehicles = \
            process_video(in_path, out_path)
        return render(RESULT_PAGE, filename=f.filename, is_video=True,
                      media_url=url_for("static",
                                        filename="outputs/" + out_name),
                      counts=sorted(counts.items()),
                      frames_processed=frames_processed,
                      total_frames=total_frames,
                      total_vehicles=total_vehicles)
    except Exception as e:
        return render(ERROR_PAGE,
                      message="The file could not be processed. "
                              "Details: %s" % e)


if __name__ == "__main__":
    print("YOLO Object Detection is running.")
    print("On this computer open:  http://127.0.0.1:5000")
    print("On your phone (same WiFi) open:  http://<this-computer-IP>:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
