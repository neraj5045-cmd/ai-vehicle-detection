# 🔍 AI-Based Drowsiness Detection System

A real-time drowsiness detection system using **computer vision** and **machine learning** to monitor a user's face via webcam, detect signs of drowsiness (eye closure, yawning, head nodding), and trigger audiovisual alerts.

Built with **Python**, **OpenCV**, **dlib**, and **scikit-learn**.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 👁️ Eye Aspect Ratio (EAR) | Monitors eye openness in real-time |
| 🗣️ Yawning Detection (MAR) | Detects yawning via mouth aspect ratio |
| 🔄 Head Pose Estimation | Detects head nodding using solvePnP |
| 🔊 Alarm System | Audio alerts via pygame when drowsiness detected |
| 🤖 ML Classifier | SVM/Random Forest eye state classifier |
| 📊 Live Metrics | Real-time EAR, MAR, blink count, FPS display |
| 🖥️ GUI Application | Tkinter GUI with start/stop, sliders, log viewer |
| 📝 Event Logging | CSV logging of all drowsiness events |
| ⚙️ Configurable | Adjustable thresholds and sensitivity settings |

---

## 📁 Project Structure

```
drowsiness_detection/
├── main.py                  # CLI entry point
├── gui_app.py               # Tkinter GUI application
├── detector/
│   ├── face_detector.py     # Face & landmark detection (dlib)
│   ├── ear_calculator.py    # Eye Aspect Ratio calculation
│   ├── mar_calculator.py    # Mouth Aspect Ratio calculation
│   ├── head_pose.py         # Head pose estimation
│   ├── drowsiness_monitor.py # State machine for alert logic
│   └── ml_classifier.py     # ML-based eye state classifier
├── alerts/
│   ├── alarm.py             # Alarm sound playback
│   └── alarm.wav            # Auto-generated alarm tone
├── utils/
│   ├── config.py            # All configurable settings
│   ├── logger.py            # CSV event logger
│   └── visualization.py     # OpenCV drawing helpers
├── ml/
│   ├── train_model.py       # ML training script
│   ├── preprocess.py        # Feature extraction utilities
│   └── model.pkl            # Trained model (generated)
├── models/
│   └── shape_predictor_68_face_landmarks.dat  (download required)
├── docs/
│   ├── documentation.md     # Full technical documentation
│   ├── ear_explanation.md   # EAR mathematical explanation
│   └── flowchart.md         # System flowchart (Mermaid)
├── logs/
│   └── drowsiness_log.csv   # Event log (generated at runtime)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Webcam (built-in or external)
- Windows / macOS / Linux

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/drowsiness-detection.git
cd drowsiness-detection
```

### Step 2: Create Virtual Environment (Recommended)

**Using venv:**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

**Using Anaconda:**
```bash
conda create -n drowsiness python=3.9
conda activate drowsiness
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note on dlib installation:** If `pip install dlib` fails, try:
> ```bash
> # Windows — install CMake first:
> pip install cmake
> pip install dlib
>
> # Or use conda:
> conda install -c conda-forge dlib
> ```

### Step 4: Download the Facial Landmark Model

Download `shape_predictor_68_face_landmarks.dat`:

1. Go to: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
2. Extract the `.bz2` file (use 7-Zip on Windows)
3. Place the `.dat` file in the `models/` folder:
   ```
   models/shape_predictor_68_face_landmarks.dat
   ```

---

## 💻 Usage

### CLI Mode (OpenCV Window)
```bash
python main.py
```

**Options:**
```bash
python main.py --camera 0         # Camera index
python main.py --threshold 0.22   # EAR threshold
python main.py --frames 25        # Consecutive frames
python main.py --no-alarm         # Disable alarm
python main.py --use-ml           # Use ML classifier
python main.py --help             # All options
```

**Keyboard Controls:**
| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `p` | Pause / Resume |
| `s` | Save screenshot |
| `r` | Reset counters |
| `a` | Toggle alarm |

### GUI Mode (Tkinter)
```bash
python gui_app.py
```

Features start/stop buttons, real-time threshold sliders, metrics panel, and event log.

### Train ML Model
```bash
python -m ml.train_model
```

Trains SVM, Random Forest, and Logistic Regression classifiers, compares with rule-based EAR, and saves the best model.

---

## 🧮 How EAR Works

The **Eye Aspect Ratio** (Soukupová & Čech, 2016) measures eye openness using 6 landmark points:

```
         p2 ---- p3
        /          \
  p1 ---            --- p4
        \          /
         p6 ---- p5
```

**Formula:**
```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 × ||p1 - p4||)
```

- **Open eye:** EAR ≈ 0.25 – 0.35
- **Closed eye:** EAR ≈ 0.05 – 0.15
- **Drowsiness threshold:** EAR < 0.25 for 20+ consecutive frames

See [docs/ear_explanation.md](docs/ear_explanation.md) for the full mathematical explanation.

---

## ⚙️ Configuration

All settings are in `utils/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EAR_THRESHOLD` | 0.25 | Eye closure threshold |
| `EAR_CONSEC_FRAMES` | 20 | Frames before alert |
| `MAR_THRESHOLD` | 0.7 | Yawning threshold |
| `HEAD_NOD_PITCH_THRESHOLD` | 15° | Head nod angle |
| `CAMERA_INDEX` | 0 | Webcam index |
| `ALARM_VOLUME` | 0.8 | Alarm volume (0–1) |

---

## 🚗 Deployment Ideas

- **Desktop Application:** Package with PyInstaller (`pyinstaller --onefile main.py`)
- **API Server:** Wrap in Flask/FastAPI for mobile app integration
- **Car Safety System:** Run on Raspberry Pi with USB camera
- **Driver Monitoring:** Integrate with OBD-II for vehicle data correlation

---

## 📚 References

- Soukupová, T. & Čech, J. (2016). "Real-Time Eye Blink Detection using Facial Landmarks"
- King, D. E. (2009). "Dlib-ml: A Machine Learning Toolkit"
- dlib 68-landmark model: http://dlib.net/face_landmark_detection.py.html

---

## 📄 License

This project is licensed under the MIT License.
