# Vehicle Detection and Counting System

> A complete, fully local AI web application for detecting and counting vehicles in live camera feeds, photos, and videos. Built with YOLOv8 and Flask. The model file is included in this repository, so after a one-time install the system works with no internet and no cloud.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Then open the app in your browser:

- On the same computer: http://127.0.0.1:5000
- On your phone (same WiFi as the computer): http://YOUR-COMPUTER-IP:5000

## Tech Stack

- **Language:** Python 3
- **AI Model:** YOLOv8n (Ultralytics), included as `yolov8n.pt`
- **Tracking:** ByteTrack (built into Ultralytics track mode)
- **Computer Vision:** OpenCV
- **Web Framework:** Flask (single-file application, no external templates or CDN resources)
- **Video Encoding:** imageio-ffmpeg (H.264 re-encode so result videos play in every browser)
- **Frontend:** HTML, CSS, and JavaScript inside `app.py`, browser camera via `getUserMedia`

## System Architecture

```
Browser (Laptop / Phone)
  ├── Live Camera Page ──► camera frames ──► POST /detect ──► YOLOv8 detection
  └── Upload Page ───────► photo / video ──► POST /upload ──► detection / tracking + counting
                                                              │
Result Pages ◄── counts, boxes, result photo / video ◄────────┘
```

Everything runs on the local machine. The Flask server binds to `0.0.0.0:5000`, so any device on the same WiFi can open the app. No frame, photo, or video ever leaves the machine.

### Single-File Design

The complete application lives in one file, `app.py`:

| Part of `app.py` | Purpose |
|------------------|---------|
| Flask routes | Home page, Live Camera page, `/detect` endpoint, `/upload` endpoint |
| Inline templates | All HTML, CSS, and JavaScript for both pages |
| `process_video` | Video detection, tracking, counting, and result video writing |
| Photo processing | Single-image detection with boxes and per-class counts |
| Model loading | Loads the bundled `yolov8n.pt` once at startup |

---

## Modules & Working Flow

### 1. Home Page

**Route:** `GET /`

The home page links to the two working pages of the system:

- **Live Camera** for real-time detection
- **Upload Video or Photo** for file-based detection and counting

---

### 2. Live Camera Detection

**Routes:** `GET /live`, `POST /detect`

#### Working Flow

1. The browser opens the device camera with `getUserMedia`
2. A frame is captured from the camera about every 250 ms
3. The frame is sent to the server at `POST /detect`
4. YOLOv8 runs detection on the frame
5. The server returns the detected objects (box coordinates, class name, confidence)
6. The browser draws green boxes with names on a canvas over the camera view
7. A "Found now" panel shows the live count of each class in the current frame

#### Notes

- Detection is per-frame on the live page; there is no tracking or passing-count on this page
- On a laptop, open the app at `127.0.0.1:5000`. Some phone browsers block camera access on plain `http://` LAN addresses; the Upload page works fully on phones in all cases

---

### 3. Photo Detection

**Route:** `POST /upload` (photo file)

#### Working Flow

1. The user uploads a photo on the Upload page
2. YOLOv8 detects all objects in the photo
3. Boxes with class names are drawn on the photo
4. The result page shows the marked photo and a count table (how many of each class were found)

---

### 4. Video Detection & Vehicle Tracking

**Route:** `POST /upload` (video file), handled by `process_video` in `app.py`

#### Working Flow

1. The user uploads a video on the Upload page
2. The video is processed frame by frame with YOLOv8 in **track mode**
3. ByteTrack assigns every vehicle a **unique track ID** and follows it across frames
4. Each vehicle is drawn with a box, its class name, and its track ID
5. The counting engine (Module 5) updates the total as vehicles cross the line
6. The running total, `Vehicles passed: N`, is written onto every frame of the result video
7. The result video is re-encoded to H.264 and saved in `static/outputs/`
8. The result page shows the result video, the total as the headline, and a per-class table

---

### 5. Vehicle Counting Engine

This is the core of the system. It counts **near, passing vehicles, each exactly once**, as one combined total.

#### Counting Rules

| Rule | Detail |
|------|--------|
| Counting line | A yellow line drawn at **75% of the frame height**, across the near part of the road |
| Counted classes | Car, bus, truck, motorcycle (one combined total) |
| Count trigger | A vehicle's track ID crosses the counting line |
| Once only | A track ID is stored in the counted set after counting and is never counted again |
| Box colour before counting | **Blue** |
| Box colour after counting | **Green** |
| Total shown | Burned into the result video and shown as the result page headline |

#### Vehicle States

```
detected (blue box) → crosses the counting line → counted (green box, total +1)
```

#### Counting Notes

- Vehicles that first appear below the line are not counted; the design counts vehicles that pass through the near zone
- The far carriageway is outside the counting design; the system is built for the near side of the road

---

### 6. Road-Class Filtering

**Location:** `process_video` in `app.py` (video uploads only)

In uploaded videos, detections are filtered through a whitelist of road classes before drawing, tracking, or counting:

| Kept (road classes) | Dropped (all other COCO classes) |
|---------------------|-----------------------------------|
| person, bicycle, car, motorcycle, bus, truck | train, boat, airplane, traffic light, and every other non-road class |

This filter exists because the base model sometimes labelled an empty carriageway as a "train" in early tests (799 false detections in one test video). After the filter, false off-road detections dropped to zero, and the vehicle count stayed correct.

Photo detection and the live camera page are not filtered; they show everything the model finds.

---

### 7. Result Video Encoding

Raw processed videos do not always play in browsers, so every result video is re-encoded before it is shown:

1. Frames are written with OpenCV during processing
2. The finished video is re-encoded to **H.264 (yuv420p)** using the ffmpeg binary bundled with `imageio-ffmpeg`
3. The final file is saved in `static/outputs/` and served by Flask

---

## Detection Classes

The YOLOv8n model is a standard COCO model. The classes that matter to this system:

| Class | Used for counting | Shown in video mode |
|-------|-------------------|---------------------|
| car | Yes | Yes |
| bus | Yes | Yes |
| truck | Yes | Yes |
| motorcycle | Yes | Yes |
| bicycle | No | Yes |
| person | No | Yes |
| All other COCO classes | No | No (filtered out) |

---

## Test Results

All results below were produced by the app itself through its own Upload page.

| Test | Source | Result |
|------|--------|--------|
| Highway test | Aerial highway video, 30.9 s, 1280×720 | **28 vehicles passed** (earlier test video), **12 vehicles passed** on the side-view highway clip |
| Real CCTV test | Safe City Lahore CCTV clip (Punjab Safe Cities Authority), 15 s | **7 vehicles passed** |
| Busy road test | Traffic video shared from Pinterest, 3 min, both directions | **144 vehicles passed** (the demo-result.mp4 in this repository) |

### Honest Notes on the Results

- The counts are the app's line-crossing counts, not hand-verified censuses
- In dense, slow, queued traffic, track IDs can change when the tracker loses a vehicle; a vehicle whose ID changes near the line can affect the count
- The 3-minute demo video loops the same road segment, so a vehicle that passes again in the repeated loop is counted again; 144 is the number of passes, not unique vehicles
- Vehicle type labels can swap between similar classes (a van may be labelled "truck", because COCO has no van class); the combined total is the reliable figure

---

## A Helpful Tip

This project uses the **YOLOv8n** model because it is small and fast on a normal computer or CPU-only server. If you have a good GPU, you can use a bigger model such as **YOLOv8m**, **YOLOv8l**, or **YOLO11** for better accuracy and better results. Only the model file name in `app.py` needs to change.

---

## Limitations

- Vehicle type labels are not fully reliable with the small model; counts are reliable, types are indicative
- Very small or distant vehicles may be missed
- Counting is designed for the near side of the road and a fixed camera angle; a straight top-down camera view detects poorly
- Processing long videos on CPU takes time (a 3-minute video took about 21 minutes on a shared CPU)

---

## Future Plans

- Improve counting accuracy with a bigger model on a GPU machine
- Test on more live CCTV cameras
- Add a simple dashboard for daily and hourly vehicle counts

---

## Author

**Zayyan Sudozai**

Always learning. Always building.
