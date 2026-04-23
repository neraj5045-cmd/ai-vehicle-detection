"""
gui_app.py — Drowsiness Detection System (Tkinter GUI)
========================================================
Full-featured GUI with live webcam feed, start/stop controls,
adjustable thresholds, and real-time metrics display.

Usage: python gui_app.py
"""

import os, sys, time, threading
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
import imutils
from PIL import Image, ImageTk

from detector.face_detector import FaceDetector
from detector.ear_calculator import calculate_ear, calculate_avg_ear
from detector.mar_calculator import calculate_mar
from detector.head_pose import HeadPoseEstimator
from detector.drowsiness_monitor import DrowsinessMonitor
from detector.ml_classifier import EyeStateClassifier
from alerts.alarm import AlarmSystem
from utils.config import (
    EAR_THRESHOLD, EAR_CONSEC_FRAMES, MAR_THRESHOLD,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, SHAPE_PREDICTOR_PATH
)
from utils.logger import DrowsinessLogger
from utils.visualization import (
    draw_face_bounding_box, draw_eye_contours, draw_mouth_contour,
    draw_metrics_panel, draw_warning_banner, draw_ear_bar
)


class DrowsinessDetectionApp:
    """Tkinter GUI application for real-time drowsiness detection."""

    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection System")
        self.root.geometry("960x700")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)

        # State
        self.running = False
        self.cap = None
        self.face_detector = None
        self.monitor = None
        self.head_pose = None
        self.alarm = None
        self.logger = None

        self._build_ui()
        self._init_detector()

    def _build_ui(self):
        """Build the GUI layout."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TFrame", background="#1a1a2e")
        style.configure("Dark.TLabel", background="#1a1a2e", foreground="#e0e0e0", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#1a1a2e", foreground="#00d4ff", font=("Segoe UI", 16, "bold"))
        style.configure("Metric.TLabel", background="#16213e", foreground="#00ff88", font=("Consolas", 12))
        style.configure("Alert.TLabel", background="#e74c3c", foreground="white", font=("Segoe UI", 14, "bold"))
        style.configure("Start.TButton", font=("Segoe UI", 11, "bold"))
        style.configure("Stop.TButton", font=("Segoe UI", 11, "bold"))

        # Title
        ttk.Label(self.root, text="🔍 Drowsiness Detection System", style="Title.TLabel").pack(pady=(10,5))

        # Main container
        main_frame = ttk.Frame(self.root, style="Dark.TFrame")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left: Video feed
        left = ttk.Frame(main_frame, style="Dark.TFrame")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(left, bg="#0f0f23", width=640, height=480)
        self.video_label.pack(padx=5, pady=5)

        # Right: Controls & Metrics
        right = ttk.Frame(main_frame, style="Dark.TFrame", width=280)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right.pack_propagate(False)

        # Controls section
        ctrl = tk.LabelFrame(right, text="Controls", bg="#16213e", fg="#00d4ff", font=("Segoe UI", 10, "bold"))
        ctrl.pack(fill=tk.X, padx=5, pady=5)

        btn_frame = tk.Frame(ctrl, bg="#16213e")
        btn_frame.pack(pady=5)
        self.start_btn = tk.Button(btn_frame, text="▶ Start", command=self.start_detection,
                                    bg="#00b894", fg="white", font=("Segoe UI", 10, "bold"), width=10)
        self.start_btn.pack(side=tk.LEFT, padx=3)
        self.stop_btn = tk.Button(btn_frame, text="■ Stop", command=self.stop_detection,
                                   bg="#e74c3c", fg="white", font=("Segoe UI", 10, "bold"), width=10, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=3)

        # Threshold sliders
        sliders = tk.LabelFrame(right, text="Thresholds", bg="#16213e", fg="#00d4ff", font=("Segoe UI", 10, "bold"))
        sliders.pack(fill=tk.X, padx=5, pady=5)

        tk.Label(sliders, text="EAR Threshold:", bg="#16213e", fg="#e0e0e0", font=("Segoe UI", 9)).pack(anchor=tk.W, padx=5)
        self.ear_slider = tk.Scale(sliders, from_=0.15, to=0.35, resolution=0.01, orient=tk.HORIZONTAL,
                                    bg="#16213e", fg="#00ff88", troughcolor="#0f3460", highlightthickness=0,
                                    font=("Consolas", 9))
        self.ear_slider.set(EAR_THRESHOLD)
        self.ear_slider.pack(fill=tk.X, padx=5)

        tk.Label(sliders, text="Consec. Frames:", bg="#16213e", fg="#e0e0e0", font=("Segoe UI", 9)).pack(anchor=tk.W, padx=5)
        self.frames_slider = tk.Scale(sliders, from_=5, to=50, orient=tk.HORIZONTAL,
                                       bg="#16213e", fg="#00ff88", troughcolor="#0f3460", highlightthickness=0,
                                       font=("Consolas", 9))
        self.frames_slider.set(EAR_CONSEC_FRAMES)
        self.frames_slider.pack(fill=tk.X, padx=5)

        # Alarm toggle
        self.alarm_var = tk.BooleanVar(value=True)
        tk.Checkbutton(sliders, text="Enable Alarm", variable=self.alarm_var,
                        bg="#16213e", fg="#e0e0e0", selectcolor="#0f3460", font=("Segoe UI", 9),
                        activebackground="#16213e", activeforeground="#e0e0e0").pack(anchor=tk.W, padx=5, pady=3)

        # Metrics section
        metrics = tk.LabelFrame(right, text="Live Metrics", bg="#16213e", fg="#00d4ff", font=("Segoe UI", 10, "bold"))
        metrics.pack(fill=tk.X, padx=5, pady=5)

        self.ear_label = tk.Label(metrics, text="EAR: 0.000", bg="#16213e", fg="#00ff88", font=("Consolas", 11))
        self.ear_label.pack(anchor=tk.W, padx=10, pady=2)
        self.mar_label = tk.Label(metrics, text="MAR: 0.000", bg="#16213e", fg="#00ff88", font=("Consolas", 11))
        self.mar_label.pack(anchor=tk.W, padx=10, pady=2)
        self.blink_label = tk.Label(metrics, text="Blinks: 0", bg="#16213e", fg="#00ff88", font=("Consolas", 11))
        self.blink_label.pack(anchor=tk.W, padx=10, pady=2)
        self.fps_label = tk.Label(metrics, text="FPS: 0", bg="#16213e", fg="#00ff88", font=("Consolas", 11))
        self.fps_label.pack(anchor=tk.W, padx=10, pady=2)

        # Status
        self.status_label = tk.Label(right, text="STATUS: IDLE", bg="#16213e", fg="#00d4ff",
                                      font=("Segoe UI", 13, "bold"), relief=tk.RIDGE, padx=10, pady=8)
        self.status_label.pack(fill=tk.X, padx=5, pady=5)

        # Log viewer
        log_frame = tk.LabelFrame(right, text="Event Log", bg="#16213e", fg="#00d4ff", font=("Segoe UI", 10, "bold"))
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.log_text = tk.Text(log_frame, height=6, bg="#0f0f23", fg="#a0a0a0", font=("Consolas", 8),
                                 state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _init_detector(self):
        try:
            self.face_detector = FaceDetector(predictor_path=SHAPE_PREDICTOR_PATH)
            self._log("Face detector loaded successfully.")
        except FileNotFoundError as e:
            self._log(f"ERROR: {e}")
            self.start_btn.config(state=tk.DISABLED)

    def _log(self, msg):
        self.log_text.config(state=tk.NORMAL)
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def start_detection(self):
        if self.running: return
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self._log("ERROR: Could not open camera."); return

        self.monitor = DrowsinessMonitor(
            ear_threshold=self.ear_slider.get(),
            ear_consec_frames=self.frames_slider.get()
        )
        self.head_pose = HeadPoseEstimator(FRAME_WIDTH, FRAME_HEIGHT)
        self.alarm = AlarmSystem(enabled=self.alarm_var.get())
        self.logger = DrowsinessLogger()

        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self._log("Detection started.")
        self._update_frame()

    def stop_detection(self):
        self.running = False
        if self.cap: self.cap.release()
        if self.alarm: self.alarm.stop()
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_label.config(text="STATUS: IDLE", bg="#16213e", fg="#00d4ff")
        self._log("Detection stopped.")

    def _update_frame(self):
        if not self.running: return

        ret, frame = self.cap.read()
        if not ret:
            self._log("Camera read failed."); self.stop_detection(); return

        frame = imutils.resize(frame, width=FRAME_WIDTH)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detect_faces(gray)

        # Update threshold from slider in real time
        self.monitor.ear_threshold = self.ear_slider.get()
        self.monitor.ear_consec_frames = self.frames_slider.get()

        ear, mar, pitch = 0.0, 0.0, 0.0
        for face_rect in faces:
            draw_face_bounding_box(frame, face_rect)
            landmarks = self.face_detector.get_landmarks(gray, face_rect)
            left_eye, right_eye = self.face_detector.get_eye_landmarks(landmarks)
            mouth = self.face_detector.get_mouth_landmarks(landmarks)
            inner_mouth = self.face_detector.get_inner_mouth_landmarks(landmarks)

            ear = calculate_avg_ear(left_eye, right_eye)
            mar = calculate_mar(inner_mouth)
            _, pitch = self.head_pose.is_nodding(landmarks)

            draw_eye_contours(frame, left_eye, right_eye)
            draw_mouth_contour(frame, mouth)
            break

        report = self.monitor.update(ear, mar, pitch)

        # Update GUI metrics
        self.ear_label.config(text=f"EAR: {ear:.3f}", fg="#ff4444" if ear < self.ear_slider.get() else "#00ff88")
        self.mar_label.config(text=f"MAR: {mar:.3f}", fg="#ff8800" if mar > MAR_THRESHOLD else "#00ff88")
        self.blink_label.config(text=f"Blinks: {report['blink_count']}")

        if report["is_drowsy"]:
            self.status_label.config(text="⚠ DROWSY!", bg="#e74c3c", fg="white")
            draw_warning_banner(frame, "DROWSINESS ALERT!")
            if self.alarm_var.get() and self.alarm: self.alarm.start()
            self._log("DROWSINESS DETECTED!")
        elif report["is_yawning"]:
            self.status_label.config(text="YAWNING", bg="#f39c12", fg="white")
            draw_warning_banner(frame, "YAWNING", (0,165,255))
        else:
            self.status_label.config(text="STATUS: AWAKE", bg="#16213e", fg="#00ff88")
            if self.alarm: self.alarm.stop()

        # Convert frame to Tkinter-compatible image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        if self.running:
            self.root.after(15, self._update_frame)

    def on_close(self):
        self.stop_detection()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = DrowsinessDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
