"""
ear_calculator.py — Eye Aspect Ratio (EAR) Calculation
=======================================================
Implements the EAR formula from Soukupová & Čech (2016) to measure
how "open" or "closed" an eye is using 6 landmark points.

Mathematical Formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)

Where p1..p6 are the six eye landmarks in order:
    p1 = left corner, p2 = upper-left, p3 = upper-right,
    p4 = right corner, p5 = lower-right, p6 = lower-left

The EAR value is roughly constant (~0.3) when the eye is open
and drops close to 0 when the eye is closed.
"""

import numpy as np
from scipy.spatial import distance as dist


def calculate_ear(eye_landmarks):
    """
    Calculate the Eye Aspect Ratio for a single eye.

    The EAR is computed from 6 (x, y) landmark points that outline the eye.
    Two vertical distances (p2-p6, p3-p5) are averaged and divided by
    one horizontal distance (p1-p4).

    Args:
        eye_landmarks (np.ndarray): Array of shape (6, 2) containing the
            six eye landmark coordinates in order:
            [left_corner, upper_left, upper_right, right_corner, lower_right, lower_left]

    Returns:
        float: The EAR value. Typical range:
            - Open eye:   ~0.25 – 0.35
            - Closed eye: ~0.05 – 0.15
    """
    # Compute the Euclidean distances between the vertical eye landmarks
    # p2-p6 (upper-left to lower-left)
    vertical_1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    # p3-p5 (upper-right to lower-right)
    vertical_2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])

    # Compute the Euclidean distance between the horizontal eye landmarks
    # p1-p4 (left corner to right corner)
    horizontal = dist.euclidean(eye_landmarks[0], eye_landmarks[3])

    # Guard against division by zero (degenerate landmark detection)
    if horizontal == 0:
        return 0.0

    # Calculate EAR
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def calculate_avg_ear(left_eye, right_eye):
    """
    Calculate the average EAR across both eyes.

    Averaging both eyes provides a more robust measurement,
    accounting for slight asymmetries in face orientation.

    Args:
        left_eye (np.ndarray):  Left eye landmarks, shape (6, 2).
        right_eye (np.ndarray): Right eye landmarks, shape (6, 2).

    Returns:
        float: Average EAR of both eyes.
    """
    left_ear = calculate_ear(left_eye)
    right_ear = calculate_ear(right_eye)
    return (left_ear + right_ear) / 2.0
