"""
config.py — Centralized Configuration for Drowsiness Detection System
=====================================================================
All adjustable thresholds, paths, and settings are defined here.
Modify these values to tune the system's sensitivity and behavior.
"""

import os

# ─────────────────────────────────────────────────────────────────────
# PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────────────

# Base directory of the project (one level up from utils/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to dlib's 68 facial landmark predictor model
SHAPE_PREDICTOR_PATH = os.path.join(BASE_DIR, "models", "shape_predictor_68_face_landmarks.dat")

# Path to alarm sound file
ALARM_SOUND_PATH = os.path.join(BASE_DIR, "alerts", "alarm.wav")

# Path to ML model file
ML_MODEL_PATH = os.path.join(BASE_DIR, "ml", "model.pkl")

# Path to log directory and file
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "drowsiness_log.csv")

# ─────────────────────────────────────────────────────────────────────
# EYE ASPECT RATIO (EAR) SETTINGS
# ─────────────────────────────────────────────────────────────────────

# EAR threshold — below this value, the eye is considered "closed"
# Typical range: 0.20 – 0.30 (lower = more sensitive)
EAR_THRESHOLD = 0.25

# Number of consecutive frames the EAR must be below threshold
# to trigger a drowsiness alert (at ~30 FPS, 20 frames ≈ 0.67 seconds)
EAR_CONSEC_FRAMES = 20

# ─────────────────────────────────────────────────────────────────────
# MOUTH ASPECT RATIO (MAR) SETTINGS — Yawning Detection
# ─────────────────────────────────────────────────────────────────────

# MAR threshold — above this value, the mouth is considered "yawning"
MAR_THRESHOLD = 0.7

# Number of consecutive frames the MAR must be above threshold
MAR_CONSEC_FRAMES = 15

# ─────────────────────────────────────────────────────────────────────
# HEAD POSE ESTIMATION SETTINGS
# ─────────────────────────────────────────────────────────────────────

# Pitch angle threshold (degrees) for detecting a "nod" (head drop)
HEAD_NOD_PITCH_THRESHOLD = 15.0

# Number of consecutive frames the head must be nodded
HEAD_NOD_CONSEC_FRAMES = 10

# ─────────────────────────────────────────────────────────────────────
# CAMERA SETTINGS
# ─────────────────────────────────────────────────────────────────────

# Default camera index (0 = built-in webcam, 1 = external, etc.)
CAMERA_INDEX = 0

# Frame width and height for processing (smaller = faster)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ─────────────────────────────────────────────────────────────────────
# DISPLAY / UI SETTINGS
# ─────────────────────────────────────────────────────────────────────

# Colors (BGR format for OpenCV)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_CYAN = (255, 255, 0)

# Font settings
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# ─────────────────────────────────────────────────────────────────────
# ALARM SETTINGS
# ─────────────────────────────────────────────────────────────────────

# Whether to play alarm sound by default
ALARM_ENABLED = True

# Alarm volume (0.0 to 1.0)
ALARM_VOLUME = 0.8

# ─────────────────────────────────────────────────────────────────────
# LOGGING SETTINGS
# ─────────────────────────────────────────────────────────────────────

# Whether to enable event logging by default
LOGGING_ENABLED = True

# ─────────────────────────────────────────────────────────────────────
# FACIAL LANDMARK INDICES (from dlib's 68-point model)
# ─────────────────────────────────────────────────────────────────────
# These are defined by the iBUG 300-W scheme:
#   Right eye: points 36–41
#   Left eye:  points 42–47
#   Mouth:     points 48–67 (outer: 48–59, inner: 60–67)
#   Nose tip:  point 30
#   Chin:      point 8

# Eye landmark index ranges (used by imutils.face_utils)
RIGHT_EYE_START = 36
RIGHT_EYE_END = 42
LEFT_EYE_START = 42
LEFT_EYE_END = 48

# Mouth landmark index ranges
MOUTH_START = 48
MOUTH_END = 68

# Inner mouth for MAR calculation
INNER_MOUTH_START = 60
INNER_MOUTH_END = 68
