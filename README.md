# Vehicle Detection and Counting System

An AI-based vehicle detection and counting system built with YOLOv8 and Python. It detects vehicles in a live camera feed, a photo, or a video, tracks every vehicle with a unique ID, and counts each vehicle one time only when it crosses the counting line. Once counted, the vehicle's box turns green, so the same vehicle is never counted twice.

## Features

- Live camera detection with labelled bounding boxes
- Photo and video detection and counting
- Vehicle tracking with unique IDs (ByteTrack)
- One combined total for all vehicle types
- In uploaded videos, only road classes are used (person, bicycle, car, motorcycle, bus, truck)
- Runs 100% locally, no internet or cloud needed after the one-time install

## Tech Stack

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Flask

## How to Run

1. Install the requirements (first time only, needs internet):

```
pip install -r requirements.txt
```

2. Start the app:

```
python app.py
```

3. Open in your browser:

- On the same computer: http://127.0.0.1:5000
- On your phone (same WiFi): http://YOUR-COMPUTER-IP:5000

## How Counting Works

- Every detected vehicle gets a blue box with its name and a unique track ID.
- A yellow counting line is drawn across the near part of the frame.
- When a vehicle crosses the line, it is counted once and its box turns green.
- The running total is shown on the result video and on the result page.

## Demo

`demo-result.mp4` is a real result produced by this app on a traffic video: 144 vehicles counted.

## Note

The small YOLOv8n model is fast on a normal computer. If you have a good GPU, you can use a bigger model such as YOLOv8m, YOLOv8l, or YOLO11 for better accuracy. Vehicle type labels (car, bus, truck) can sometimes swap between similar classes; the combined count is the reliable figure.

## Author

Zayyan Sudozai
