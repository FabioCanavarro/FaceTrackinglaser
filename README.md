# FaceTrackinglaser

An offline real-time computer vision and hardware tracking system that detects, recognizes, and tracks faces to aim a 2-axis Arduino pan-tilt laser gimbal.

---

## Architecture & Pipeline Flow

```text
Camera Frame
  -> Haar Cascade ROI Proposal (fast candidate face bounding boxes)
  -> YuNet ONNX Verification (face_detection_yunet_2023mar.onnx, 5-landmark validation)
  -> OpenCV CSRT Tracker (frame-to-frame tracking across 5-second re-detection intervals)
  -> DeepFace / ArcFace Recognition (local identity matching on detected face crops)
  -> PySerial Interpolation (9600 baud X/Y angle mapping)
  -> Arduino Pan-Tilt Servo Gimbal (dual Servo actuators on pins 10 & 11)
```

### Why This Pipeline?
- **Cascade Verification:** Running Haar Cascade (`haarcascade_frontalface_default.xml`) first proposes candidate ROIs cheaply, while YuNet ONNX filters out false positives before initializing the tracker.
- **Temporal Tracking vs. Per-Frame Detection:** Using `cv2.TrackerCSRT_create()` between 5-second full re-detections keeps frame rates smooth without running neural detection and recognition on every frame.
- **ROI-Cropping Latency Benchmark (`ResearchPaperTests/Test_arcfacespeed.py`):** Evaluates DeepFace **ArcFace** inference latency when skipping redundant full-frame detection versus running ArcFace directly on pre-cropped face ROIs.

---

## Repository Structure

```text
├── main/
│   ├── main.py                      # Main capture, tracking, recognition, and PySerial control loop
│   ├── facetrackutils.py            # YuNet ONNX wrapper, Haar+YuNet cascade helpers, ArcFace lookup
│   ├── allmodels/                   # YuNet ONNX & Haar/LBP Cascade model weights
│   └── arduino/arduino code/        # PlatformIO / Arduino sketch (Arduinocode.ino) for dual-servo control
└── ResearchPaperTests/
    ├── Test_arcfacespeed.py         # ArcFace ROI-crop latency benchmark script
    ├── nndetect.py                  # YuNet + Haar standalone detection script
    └── *.ipynb                      # Experimental evaluation notebooks
```
