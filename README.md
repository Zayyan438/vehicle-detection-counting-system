# Vehicle Detection and Counting System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black)
![Runs Locally](https://img.shields.io/badge/Runs-100%25%20Locally-brightgreen)

An AI-based system that detects vehicles in a **live camera feed, a photo, or a video**, tracks every vehicle with a unique ID, and counts each vehicle **one time only** when it crosses a counting line. Once a vehicle is counted, its box turns **green**, so the same vehicle is never counted twice.

The whole system runs **100% locally** on your own computer. No internet and no cloud are needed after the one-time install.

---

## Demo

The file **demo-result.mp4** in this repository is a real result produced by this app on a traffic video.

**Result: 144 vehicles counted.**

---

## Key Features

- Real-time vehicle detection with labelled bounding boxes
- Live camera page: detection runs on your laptop or phone camera
- Upload page: works with both photos and videos
- Every vehicle is tracked with a unique ID (ByteTrack)
- One combined total for all vehicle types (car, bus, truck, motorcycle)
- Counted vehicles turn green, uncounted vehicles stay blue
- In uploaded videos, only road classes are used (person, bicycle, car, motorcycle, bus, truck), so wrong detections like trains or boats never appear
- Works fully offline after install

---

## How Counting Works

1. The system detects every vehicle and draws a **blue box** with its name and track ID.
2. A **yellow counting line** is drawn across the near part of the frame.
3. When a vehicle crosses the line, it is **counted once** and the running total increases.
4. After counting, that vehicle's box turns **green**.
5. A vehicle is never counted a second time.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 (Ultralytics) | Vehicle detection and tracking |
| OpenCV | Video and image processing |
| Flask | Web app interface |
| ByteTrack | Vehicle tracking |

---

## Project Structure

```
vehicle-detection-counting-system/
├── app.py              # The complete web app (Flask server + detection)
├── yolov8n.pt          # YOLOv8n model (included, works offline)
├── requirements.txt    # Python packages needed
├── demo-result.mp4     # A real result video produced by the app
└── README.md           # This file
```

---

## Installation

**Step 1.** Make sure Python is installed on your computer.

**Step 2.** Install the required packages (first time only, needs internet):

```
pip install -r requirements.txt
```

**Step 3.** Start the app:

```
python app.py
```

**Step 4.** Open the app in your browser:

- On the same computer: http://127.0.0.1:5000
- On your phone (same WiFi as the computer): http://YOUR-COMPUTER-IP:5000

---

## How to Use

**Live Camera**
Open the Live Camera page, allow camera access, and the system starts detecting vehicles in real time with green boxes and names.

**Upload a Photo or Video**
Open the Upload page, choose a photo or a video, and the app returns the result with boxes, names, and the total count of vehicles that passed.

---

## Test Results

| Test Video | Result |
|---|---|
| Highway traffic (aerial view) | 28 vehicles counted |
| Safe City Lahore CCTV (real Pakistani CCTV) | 7 vehicles counted |
| Busy road video (3 minutes, both directions) | 144 vehicles counted |

---

## A Helpful Tip

This project uses the **YOLOv8n** model because it is small and fast on a normal computer. If you have a good GPU, you can use a bigger model such as **YOLOv8m**, **YOLOv8l**, or **YOLO11** for better accuracy and better results. Just replace the model file name in `app.py`.

---

## Limitations

- Vehicle type labels (car, bus, truck) can sometimes swap between similar vehicles. The combined count is the reliable figure.
- Very small or far vehicles may not be detected by the small model.
- The counting line counts vehicles on the near side of the road, by design.

---

## Future Plans

- Improve counting accuracy with a bigger model
- Test on more live CCTV cameras
- Add a simple dashboard for daily and hourly counts

---

## Author

**Zayyan Sudozai**

Always learning. Always building.
