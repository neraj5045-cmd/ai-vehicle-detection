"""
visualization.py — OpenCV Overlay Drawing Helpers
==================================================
Provides functions to draw bounding boxes, eye/mouth contours,
metric overlays, and warning banners on video frames.
"""

import cv2
import numpy as np
from utils.config import (
    COLOR_GREEN, COLOR_RED, COLOR_YELLOW, COLOR_WHITE,
    COLOR_BLACK, COLOR_ORANGE, COLOR_CYAN,
    FONT_SCALE, FONT_THICKNESS
)


def draw_face_bounding_box(frame, rect, color=COLOR_GREEN, thickness=2):
    """
    Draw a bounding box around a detected face.

    Args:
        frame:     The video frame (numpy array).
        rect:      dlib rectangle object with left/top/right/bottom.
        color:     BGR color tuple.
        thickness: Line thickness in pixels.
    """
    x1, y1 = rect.left(), rect.top()
    x2, y2 = rect.right(), rect.bottom()
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)


def draw_landmarks(frame, landmarks, color=COLOR_GREEN, radius=1):
    """
    Draw all 68 facial landmark points on the frame.

    Args:
        frame:     The video frame.
        landmarks: NumPy array of shape (68, 2) — (x, y) coordinates.
        color:     BGR color tuple.
        radius:    Point radius.
    """
    for (x, y) in landmarks:
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)


def draw_eye_contours(frame, left_eye, right_eye, color=COLOR_CYAN, thickness=1):
    """
    Draw contours around both eyes.

    Args:
        frame:     The video frame.
        left_eye:  NumPy array of left eye landmark points.
        right_eye: NumPy array of right eye landmark points.
        color:     BGR color tuple.
        thickness: Line thickness.
    """
    left_hull = cv2.convexHull(left_eye)
    right_hull = cv2.convexHull(right_eye)
    cv2.drawContours(frame, [left_hull], -1, color, thickness)
    cv2.drawContours(frame, [right_hull], -1, color, thickness)


def draw_mouth_contour(frame, mouth, color=COLOR_ORANGE, thickness=1):
    """
    Draw contour around the mouth region.

    Args:
        frame: The video frame.
        mouth: NumPy array of mouth landmark points.
        color: BGR color tuple.
    """
    mouth_hull = cv2.convexHull(mouth)
    cv2.drawContours(frame, [mouth_hull], -1, color, thickness)


def draw_metrics_panel(frame, ear, mar, blink_count, status, fps=0):
    """
    Draw a semi-transparent metrics panel in the top-left corner.

    Displays:
      - EAR (Eye Aspect Ratio)
      - MAR (Mouth Aspect Ratio)
      - Blink count
      - Status (AWAKE / DROWSY / YAWNING)
      - FPS

    Args:
        frame:       The video frame.
        ear (float): Current EAR value.
        mar (float): Current MAR value.
        blink_count: Total blink count.
        status:      Current status string.
        fps:         Frames per second.
    """
    # Create semi-transparent overlay
    overlay = frame.copy()
    panel_h, panel_w = 170, 260
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_BLACK, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Panel border
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), COLOR_CYAN, 1)

    # Title
    cv2.putText(frame, "METRICS", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1)

    # Draw separator line
    cv2.line(frame, (20, 42), (250, 42), COLOR_CYAN, 1)

    # Metric values
    y_offset = 65
    line_height = 25

    metrics = [
        (f"EAR:    {ear:.3f}", COLOR_GREEN if ear > 0.25 else COLOR_RED),
        (f"MAR:    {mar:.3f}", COLOR_GREEN if mar < 0.7 else COLOR_ORANGE),
        (f"Blinks: {blink_count}", COLOR_WHITE),
        (f"Status: {status}", COLOR_GREEN if status == "AWAKE" else COLOR_RED),
        (f"FPS:    {fps:.0f}", COLOR_WHITE),
    ]

    for text, color in metrics:
        cv2.putText(frame, text, (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, 1)
        y_offset += line_height


def draw_warning_banner(frame, message="DROWSINESS ALERT!", color=COLOR_RED):
    """
    Draw a flashing warning banner across the top of the frame.

    Args:
        frame:   The video frame.
        message: Warning text to display.
        color:   Banner color.
    """
    h, w = frame.shape[:2]
    banner_h = 60

    # Semi-transparent red banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - banner_h), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Warning text centered
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
    text_x = (w - text_size[0]) // 2
    text_y = h - (banner_h - text_size[1]) // 2

    cv2.putText(frame, message, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_WHITE, 2)


def draw_ear_bar(frame, ear, threshold=0.25):
    """
    Draw a vertical EAR bar gauge on the right side of the frame.

    Args:
        frame:     The video frame.
        ear:       Current EAR value.
        threshold: EAR threshold line.
    """
    h, w = frame.shape[:2]
    bar_x = w - 50
    bar_y_top = 20
    bar_y_bottom = 200
    bar_w = 25
    bar_height = bar_y_bottom - bar_y_top

    # Background
    cv2.rectangle(frame, (bar_x, bar_y_top), (bar_x + bar_w, bar_y_bottom),
                  COLOR_BLACK, -1)
    cv2.rectangle(frame, (bar_x, bar_y_top), (bar_x + bar_w, bar_y_bottom),
                  COLOR_WHITE, 1)

    # Fill level (clamp EAR to 0–0.5 range for visualization)
    fill_ratio = min(max(ear / 0.5, 0.0), 1.0)
    fill_h = int(bar_height * fill_ratio)
    fill_color = COLOR_GREEN if ear > threshold else COLOR_RED

    cv2.rectangle(frame, (bar_x + 1, bar_y_bottom - fill_h),
                  (bar_x + bar_w - 1, bar_y_bottom - 1), fill_color, -1)

    # Threshold line
    thresh_y = bar_y_bottom - int(bar_height * (threshold / 0.5))
    cv2.line(frame, (bar_x - 5, thresh_y), (bar_x + bar_w + 5, thresh_y),
             COLOR_YELLOW, 2)

    # Labels
    cv2.putText(frame, "EAR", (bar_x - 5, bar_y_top - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1)
