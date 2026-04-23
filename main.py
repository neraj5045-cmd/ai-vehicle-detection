"""
main.py — Drowsiness Detection System (CLI Mode)
===================================================
Real-time drowsiness detection using webcam input.

Usage:
    python main.py                    # Default settings
    python main.py --camera 1         # External webcam
    python main.py --threshold 0.22   # Custom EAR threshold
    python main.py --no-alarm         # Disable alarm
    python main.py --use-ml           # Use ML classifier

Controls: q/ESC=Quit, p=Pause, s=Screenshot, r=Reset, a=Toggle alarm
"""

import os, sys, time, argparse
import cv2
import numpy as np
import imutils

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


def parse_arguments():
    parser = argparse.ArgumentParser(description="AI-Based Drowsiness Detection System")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--threshold", type=float, default=EAR_THRESHOLD)
    parser.add_argument("--frames", type=int, default=EAR_CONSEC_FRAMES)
    parser.add_argument("--mar-threshold", type=float, default=MAR_THRESHOLD)
    parser.add_argument("--no-alarm", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--use-ml", action="store_true")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=FRAME_HEIGHT)
    parser.add_argument("--predictor", type=str, default=SHAPE_PREDICTOR_PATH)
    return parser.parse_args()


def main():
    args = parse_arguments()
    print("=" * 60)
    print("  DROWSINESS DETECTION SYSTEM — CLI Mode")
    print("=" * 60)

    # Initialize components
    try:
        face_detector = FaceDetector(predictor_path=args.predictor)
    except FileNotFoundError as e:
        print(e); sys.exit(1)

    monitor = DrowsinessMonitor(ear_threshold=args.threshold, ear_consec_frames=args.frames, mar_threshold=args.mar_threshold)
    head_pose = HeadPoseEstimator(frame_width=args.width, frame_height=args.height)
    alarm = AlarmSystem(enabled=not args.no_alarm)
    logger = DrowsinessLogger(enabled=not args.no_log)
    ml_classifier = EyeStateClassifier() if args.use_ml else None

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {args.camera}."); sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    print("[READY] Detection running. Press 'q' or ESC to quit.\n")

    paused = False
    alarm_active = not args.no_alarm
    fps_timer, fps, frame_count = time.time(), 0, 0

    try:
        while True:
            frame_count += 1
            if frame_count % 10 == 0:
                fps = 10.0 / max(time.time() - fps_timer, 0.001)
                fps_timer = time.time()

            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Could not read frame."); break

            frame = imutils.resize(frame, width=args.width)
            if paused:
                cv2.putText(frame, "PAUSED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                cv2.imshow("Drowsiness Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("p"): paused = False
                elif key == ord("q") or key == 27: break
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detect_faces(gray)
            ear, mar, pitch = 0.0, 0.0, 0.0

            for face_rect in faces:
                draw_face_bounding_box(frame, face_rect)
                landmarks = face_detector.get_landmarks(gray, face_rect)
                left_eye, right_eye = face_detector.get_eye_landmarks(landmarks)
                mouth = face_detector.get_mouth_landmarks(landmarks)
                inner_mouth = face_detector.get_inner_mouth_landmarks(landmarks)

                ear_left = calculate_ear(left_eye)
                ear_right = calculate_ear(right_eye)
                ear = calculate_avg_ear(left_eye, right_eye)

                if ml_classifier and ml_classifier.is_available():
                    pred, _ = ml_classifier.predict(left_eye, right_eye, ear_left, ear_right, args.threshold)
                    if pred == "closed": ear = min(ear, args.threshold - 0.01)

                mar = calculate_mar(inner_mouth)
                _, pitch = head_pose.is_nodding(landmarks)

                draw_eye_contours(frame, left_eye, right_eye)
                draw_mouth_contour(frame, mouth)
                head_pose.draw_pose_axes(frame, landmarks)
                break  # Process first face only

            report = monitor.update(ear, mar, pitch)

            if report["is_drowsy"]:
                draw_warning_banner(frame, "DROWSINESS ALERT!")
                if alarm_active: alarm.start()
                d = monitor.get_drowsy_duration()
                if d > 0 and int(d*10) % 10 == 0: logger.log_drowsy(ear, d)
            elif report["is_yawning"]:
                draw_warning_banner(frame, "YAWNING DETECTED", (0,165,255))
                d = monitor.get_yawn_duration()
                if d > 0 and int(d*10) % 10 == 0: logger.log_yawn(mar, d)
            elif report["is_nodding"]:
                draw_warning_banner(frame, "HEAD NOD DETECTED", (0,165,255))
            else:
                alarm.stop()

            draw_metrics_panel(frame, ear, mar, report["blink_count"], report["status"], fps)
            draw_ear_bar(frame, ear, args.threshold)
            cv2.imshow("Drowsiness Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27: break
            elif key == ord("p"): paused = True
            elif key == ord("s"):
                path = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(path, frame); print(f"[SCREENSHOT] {path}")
            elif key == ord("r"): monitor.reset(); print("[RESET]")
            elif key == ord("a"):
                alarm_active = not alarm_active
                if not alarm_active: alarm.stop()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        cap.release(); cv2.destroyAllWindows(); alarm.cleanup()
        print("[DONE] System stopped.")

if __name__ == "__main__":
    main()
