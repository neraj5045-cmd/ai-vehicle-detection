# Technical Documentation — Drowsiness Detection System

## 1. System Architecture

The system follows a modular pipeline architecture:

```
Camera → Frame Capture → Face Detection → Landmark Extraction
    → Feature Calculation (EAR/MAR/Pose) → Drowsiness Monitor
    → Alert System → UI Visualization → Display
```

### Component Responsibilities

| Component | File | Role |
|-----------|------|------|
| Face Detector | `detector/face_detector.py` | Locates faces and extracts 68 landmarks using dlib |
| EAR Calculator | `detector/ear_calculator.py` | Computes Eye Aspect Ratio from 6 eye points |
| MAR Calculator | `detector/mar_calculator.py` | Computes Mouth Aspect Ratio for yawning |
| Head Pose | `detector/head_pose.py` | Estimates 3D head orientation via solvePnP |
| Drowsiness Monitor | `detector/drowsiness_monitor.py` | State machine tracking consecutive alert frames |
| ML Classifier | `detector/ml_classifier.py` | Optional ML-based eye state prediction |
| Alarm | `alerts/alarm.py` | Non-blocking audio playback via pygame |
| Logger | `utils/logger.py` | CSV event logging |
| Visualization | `utils/visualization.py` | OpenCV overlay drawing |
| Config | `utils/config.py` | Centralized settings |

---

## 2. Algorithm Details

### 2.1 Face Detection
- Uses dlib's **HOG (Histogram of Oriented Gradients)** frontal face detector
- Processes grayscale images for speed
- Returns bounding rectangles for each detected face

### 2.2 Facial Landmarks
- dlib's **68-point shape predictor** trained on the iBUG 300-W dataset
- Identifies eyes (points 36–47), nose (27–35), mouth (48–67), jawline (0–16)
- Converted to NumPy arrays via `imutils.face_utils`

### 2.3 Eye Aspect Ratio (EAR)
See [ear_explanation.md](ear_explanation.md) for the full mathematical derivation.

### 2.4 Mouth Aspect Ratio (MAR)
Similar principle to EAR but for the mouth using 8 inner mouth points (indices 60–67):
```
MAR = (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (2 × ||p1-p5||)
```

### 2.5 Head Pose Estimation
1. Define 6 key 3D facial model points (nose, chin, eye corners, mouth corners)
2. Map to corresponding 2D image points from landmarks
3. Use `cv2.solvePnP` to estimate rotation/translation
4. Decompose rotation matrix to Euler angles (pitch, yaw, roll)
5. Detect nodding when pitch exceeds threshold

### 2.6 Drowsiness State Machine
The monitor tracks frame counters for each signal:
- **EAR counter:** Incremented when EAR < threshold, reset when EAR recovers
- **MAR counter:** Incremented when MAR > threshold
- **Nod counter:** Incremented when pitch > threshold
- Alert triggers when any counter exceeds its frame limit

### 2.7 ML Classifier
- Features: avg EAR, left/right EAR, EAR asymmetry, eye width-to-height ratios
- Models compared: SVM (RBF), Random Forest, Logistic Regression
- Synthetic training data based on known EAR distributions
- Falls back to rule-based EAR if model file not found

---

## 3. Performance Considerations

- **Grayscale conversion** before face detection reduces processing time
- **Single face processing** (first/largest face only) for speed
- **dlib upsampling = 0** for fastest detection (trades small-face detection)
- **Previous solvePnP solution** cached for faster iterative convergence
- **pygame non-blocking audio** — alarm doesn't freeze the main loop
- Typical performance: **25–35 FPS** on modern hardware

---

## 4. Error Handling

| Scenario | Handling |
|----------|----------|
| Missing shape predictor file | Clear error message with download instructions |
| Camera not accessible | Error message with troubleshooting steps |
| pygame not installed | Graceful fallback — alarm disabled, detection continues |
| ML model not found | Falls back to rule-based EAR |
| Frame read failure | Warning logged, loop continues |
| Landmark detection failure | Frame skipped, defaults used |

---

## 5. Deployment Options

### Desktop Application
```bash
pip install pyinstaller
pyinstaller --onefile --add-data "models;models" --add-data "alerts;alerts" main.py
```

### Flask API Server
Wrap the detection pipeline in a Flask endpoint that accepts video frames and returns drowsiness status as JSON.

### Raspberry Pi
Run on Raspberry Pi 4 with USB webcam for embedded car safety systems. Use `picamera2` for CSI cameras.

---

## 6. Future Improvements

- MediaPipe face mesh (478 landmarks, no external model file)
- PERCLOS metric (percentage of eye closure over time)
- Deep learning eye state classifier (CNN on eye region crops)
- Multi-face simultaneous monitoring
- Night vision / IR camera support
- Cloud dashboard for fleet monitoring
