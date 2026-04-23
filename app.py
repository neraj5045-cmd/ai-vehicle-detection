"""
app.py — Drowsiness Detection Web Application (Gradio)
=======================================================
A web-based interface for the drowsiness detection system using Gradio.
Designed for deployment on Hugging Face Spaces.

Provides a shareable public link for real-time drowsiness detection
via the user's browser webcam.

Usage (local):
    python app.py

Usage (with public link):
    The app automatically generates a shareable link when run.
"""

import os
import sys
import time
import numpy as np
import cv2

# ── Gradio import ───────────────────────────────────────────────────
try:
    import gradio as gr
except ImportError:
    print("[ERROR] Gradio is not installed. Install it with:")
    print("        pip install gradio")
    sys.exit(1)

# ── Project imports ─────────────────────────────────────────────────
from detector.face_detector import FaceDetector
from detector.ear_calculator import calculate_ear, calculate_avg_ear
from detector.mar_calculator import calculate_mar
from detector.head_pose import HeadPoseEstimator
from detector.drowsiness_monitor import DrowsinessMonitor
from utils.config import (
    EAR_THRESHOLD, EAR_CONSEC_FRAMES, MAR_THRESHOLD,
    FRAME_WIDTH, FRAME_HEIGHT, SHAPE_PREDICTOR_PATH
)

# ── Color constants (BGR for OpenCV) ────────────────────────────────
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_CYAN = (255, 255, 0)


# ════════════════════════════════════════════════════════════════════
# GLOBAL STATE — Shared across Gradio callbacks
# ════════════════════════════════════════════════════════════════════
face_detector = None
monitor = None
head_pose = None
fps_time = time.time()
frame_count = 0
fps = 0.0


def initialize_detector():
    """Initialize the face detector and monitoring components."""
    global face_detector, monitor, head_pose

    # Check if the model file exists
    if not os.path.isfile(SHAPE_PREDICTOR_PATH):
        # Try to download it automatically for Hugging Face Spaces
        model_dir = os.path.dirname(SHAPE_PREDICTOR_PATH)
        os.makedirs(model_dir, exist_ok=True)

        print(f"[INFO] Shape predictor not found at {SHAPE_PREDICTOR_PATH}")
        print("[INFO] Attempting automatic download...")

        try:
            import urllib.request
            import bz2

            url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            bz2_path = SHAPE_PREDICTOR_PATH + ".bz2"

            print(f"[INFO] Downloading from {url} ...")
            urllib.request.urlretrieve(url, bz2_path)

            print("[INFO] Extracting .bz2 file...")
            with open(bz2_path, "rb") as bz2_file:
                decompressed = bz2.decompress(bz2_file.read())
            with open(SHAPE_PREDICTOR_PATH, "wb") as out_file:
                out_file.write(decompressed)

            # Clean up the .bz2 file
            os.remove(bz2_path)
            print("[INFO] Model downloaded and extracted successfully!")

        except Exception as e:
            print(f"[ERROR] Could not download model: {e}")
            print("[ERROR] Please manually download shape_predictor_68_face_landmarks.dat")
            print("        from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            sys.exit(1)

    face_detector = FaceDetector(predictor_path=SHAPE_PREDICTOR_PATH)
    monitor = DrowsinessMonitor(
        ear_threshold=EAR_THRESHOLD,
        ear_consec_frames=EAR_CONSEC_FRAMES,
        mar_threshold=MAR_THRESHOLD
    )
    head_pose = HeadPoseEstimator(
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT
    )
    print("[READY] Detector initialized successfully.")


def draw_rounded_rect(frame, pt1, pt2, color, thickness, radius=10, fill=False):
    """Draw a rounded rectangle on the frame."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius

    if fill:
        # Fill the rounded rectangle
        cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(frame, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(frame, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(frame, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(frame, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(frame, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)


def draw_metrics_overlay(frame, ear, mar, blink_count, status, current_fps):
    """Draw a modern metrics panel overlay on the frame."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 190

    # Semi-transparent dark panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Panel border with accent color
    accent = COLOR_CYAN if status == "AWAKE" else COLOR_RED
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), accent, 2)

    # Title bar
    cv2.rectangle(frame, (12, 12), (10 + panel_w - 2, 38), accent, -1)
    cv2.putText(frame, "  DROWSINESS MONITOR", (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BLACK, 2)

    # Metrics
    y = 60
    line_h = 28
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55

    metrics = [
        ("EAR", f"{ear:.3f}", COLOR_GREEN if ear > EAR_THRESHOLD else COLOR_RED),
        ("MAR", f"{mar:.3f}", COLOR_GREEN if mar < MAR_THRESHOLD else COLOR_ORANGE),
        ("Blinks", f"{blink_count}", COLOR_WHITE),
        ("Status", status, COLOR_GREEN if status == "AWAKE" else COLOR_RED),
        ("FPS", f"{current_fps:.0f}", COLOR_WHITE),
    ]

    for label, value, color in metrics:
        cv2.putText(frame, f"{label}:", (22, y), font, font_scale, (150, 150, 150), 1)
        cv2.putText(frame, value, (120, y), font, font_scale, color, 2)
        y += line_h


def draw_alert_banner(frame, message, color=COLOR_RED):
    """Draw a warning banner at the bottom of the frame."""
    h, w = frame.shape[:2]
    banner_h = 55

    # Semi-transparent banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - banner_h), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Warning icon (triangle)
    icon_x = 20
    icon_y = h - banner_h + 15
    pts = np.array([[icon_x, icon_y + 25], [icon_x + 15, icon_y], [icon_x + 30, icon_y + 25]])
    cv2.fillPoly(frame, [pts], COLOR_YELLOW)
    cv2.putText(frame, "!", (icon_x + 10, icon_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_BLACK, 2)

    # Alert text centered
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    text_x = (w - text_size[0]) // 2
    text_y = h - (banner_h - text_size[1]) // 2
    cv2.putText(frame, message, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_WHITE, 2)


def draw_ear_gauge(frame, ear, threshold):
    """Draw a vertical EAR gauge on the right side of the frame."""
    h, w = frame.shape[:2]
    bar_x = w - 55
    bar_y_top = 20
    bar_y_bottom = 200
    bar_w = 28
    bar_height = bar_y_bottom - bar_y_top

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (bar_x - 5, bar_y_top - 5),
                  (bar_x + bar_w + 5, bar_y_bottom + 25), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Border
    cv2.rectangle(frame, (bar_x, bar_y_top), (bar_x + bar_w, bar_y_bottom), COLOR_WHITE, 1)

    # Fill level
    fill_ratio = min(max(ear / 0.5, 0.0), 1.0)
    fill_h = int(bar_height * fill_ratio)
    fill_color = COLOR_GREEN if ear > threshold else COLOR_RED
    cv2.rectangle(frame, (bar_x + 1, bar_y_bottom - fill_h),
                  (bar_x + bar_w - 1, bar_y_bottom - 1), fill_color, -1)

    # Threshold line
    thresh_y = bar_y_bottom - int(bar_height * (threshold / 0.5))
    cv2.line(frame, (bar_x - 8, thresh_y), (bar_x + bar_w + 8, thresh_y), COLOR_YELLOW, 2)

    # Label
    cv2.putText(frame, "EAR", (bar_x - 2, bar_y_bottom + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1)


def process_frame(frame):
    """
    Process a single webcam frame for drowsiness detection.

    This is the main callback for Gradio's streaming interface.
    It receives a frame from the browser's webcam, processes it
    through the detection pipeline, and returns the annotated frame.

    Args:
        frame: Input frame from the webcam (RGB numpy array from Gradio).

    Returns:
        Annotated frame (RGB numpy array) with detection overlays.
    """
    global face_detector, monitor, head_pose
    global fps_time, frame_count, fps

    if frame is None or face_detector is None:
        return frame

    # Gradio provides frames in RGB; OpenCV uses BGR
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # FPS calculation
    frame_count += 1
    if frame_count % 10 == 0:
        elapsed = max(time.time() - fps_time, 0.001)
        fps = 10.0 / elapsed
        fps_time = time.time()

    # Resize for consistent processing
    from imutils import resize as imutils_resize
    frame_bgr = imutils_resize(frame_bgr, width=FRAME_WIDTH)

    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detect_faces(gray)
    ear, mar, pitch = 0.0, 0.0, 0.0

    for face_rect in faces:
        # Draw face bounding box
        x1, y1 = face_rect.left(), face_rect.top()
        x2, y2 = face_rect.right(), face_rect.bottom()
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), COLOR_GREEN, 2)

        # Get landmarks
        landmarks = face_detector.get_landmarks(gray, face_rect)
        left_eye, right_eye = face_detector.get_eye_landmarks(landmarks)
        mouth = face_detector.get_mouth_landmarks(landmarks)
        inner_mouth = face_detector.get_inner_mouth_landmarks(landmarks)

        # Calculate metrics
        ear = calculate_avg_ear(left_eye, right_eye)
        mar = calculate_mar(inner_mouth)
        _, pitch = head_pose.is_nodding(landmarks)

        # Draw eye contours
        left_hull = cv2.convexHull(left_eye)
        right_hull = cv2.convexHull(right_eye)
        cv2.drawContours(frame_bgr, [left_hull], -1, COLOR_CYAN, 1)
        cv2.drawContours(frame_bgr, [right_hull], -1, COLOR_CYAN, 1)

        # Draw mouth contour
        mouth_hull = cv2.convexHull(mouth)
        cv2.drawContours(frame_bgr, [mouth_hull], -1, COLOR_ORANGE, 1)

        # Draw head pose axes
        head_pose.draw_pose_axes(frame_bgr, landmarks)

        break  # Process first face only

    # Update drowsiness state machine
    report = monitor.update(ear, mar, pitch)

    # Draw alert banners
    if report["is_drowsy"]:
        draw_alert_banner(frame_bgr, "DROWSINESS ALERT!", COLOR_RED)
    elif report["is_yawning"]:
        draw_alert_banner(frame_bgr, "YAWNING DETECTED", COLOR_ORANGE)
    elif report["is_nodding"]:
        draw_alert_banner(frame_bgr, "HEAD NOD DETECTED", COLOR_ORANGE)

    # Draw metrics overlay
    draw_metrics_overlay(frame_bgr, ear, mar,
                         report["blink_count"], report["status"], fps)

    # Draw EAR gauge
    draw_ear_gauge(frame_bgr, ear, EAR_THRESHOLD)

    # Convert back to RGB for Gradio display
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb


# ════════════════════════════════════════════════════════════════════
# GRADIO INTERFACE
# ════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
.gradio-container {
    max-width: 900px !important;
    margin: auto !important;
}
.gr-button-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
}
footer { display: none !important; }
"""

GRADIO_THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
)


def build_app():
    """Build and return the Gradio application."""

    # Initialize the detector before building the interface
    initialize_detector()

    with gr.Blocks(
        title="🔍 AI Drowsiness Detection System",
    ) as app:

        gr.Markdown(
            """
            # 🔍 AI-Based Drowsiness Detection System
            Real-time drowsiness detection using **computer vision** and **machine learning**.
            Monitors eye closure (EAR), yawning (MAR), and head nodding to detect drowsiness.

            > **How to use:** Allow camera access, and the system will automatically start monitoring your face.
            > Alerts are displayed when drowsiness signs are detected.
            """
        )

        with gr.Row():
            webcam_input = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="📹 Live Camera Feed",
            )
            output_image = gr.Image(
                label="🖥️ Detection Output",
                streaming=True,
            )

        gr.Markdown(
            """
            ---
            ### 📊 Detection Features
            | Feature | Description |
            |---------|-------------|
            | 👁️ **EAR** (Eye Aspect Ratio) | Monitors eye openness — drops below 0.25 when eyes close |
            | 🗣️ **MAR** (Mouth Aspect Ratio) | Detects yawning — rises above 0.7 when mouth opens wide |
            | 🔄 **Head Pose** | Detects head nodding using 3D pose estimation |
            | 📈 **EAR Gauge** | Visual bar on the right showing real-time EAR level |

            ---
            ### ⚙️ Thresholds
            - **EAR Threshold:** 0.25 (below = eyes closed)
            - **EAR Consecutive Frames:** 20 frames (~0.67s at 30 FPS)
            - **MAR Threshold:** 0.7 (above = yawning)

            ---
            *Built with Python, OpenCV, dlib, and Gradio.*
            """
        )

        # Connect the streaming webcam to the processing function
        webcam_input.stream(
            fn=process_frame,
            inputs=[webcam_input],
            outputs=[output_image],
        )

    return app


# ════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # Generates a public shareable link
        show_error=True,
        css=CUSTOM_CSS,
        theme=GRADIO_THEME,
    )

