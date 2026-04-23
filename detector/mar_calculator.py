"""
mar_calculator.py — Mouth Aspect Ratio (MAR) Calculation
=========================================================
Calculates the MAR to detect yawning using inner mouth landmarks.

The MAR works similarly to EAR but for the mouth:
  - When the mouth is closed, MAR ≈ 0
  - When the mouth opens wide (yawning), MAR rises above ~0.7

Formula:
    MAR = (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (2.0 * ||p1-p5||)

Where p1..p8 are the 8 inner mouth landmarks (dlib indices 60–67).
"""

import numpy as np
from scipy.spatial import distance as dist


def calculate_mar(mouth_landmarks):
    """
    Calculate the Mouth Aspect Ratio for yawning detection.

    Uses the 8 inner mouth landmarks (indices 60–67 in dlib's 68-point model)
    to compute the ratio of mouth height to mouth width.

    Args:
        mouth_landmarks (np.ndarray): Array of shape (8, 2) containing
            the inner mouth landmark coordinates.
            Index mapping (within this array):
              0 = left corner (dlib 60)
              1 = upper-left (dlib 61)
              2 = upper-center (dlib 62)
              3 = upper-right (dlib 63)
              4 = right corner (dlib 64)
              5 = lower-right (dlib 65)
              6 = lower-center (dlib 66)
              7 = lower-left (dlib 67)

    Returns:
        float: The MAR value.
            - Closed mouth: ~0.0 – 0.3
            - Open mouth:   ~0.4 – 0.6
            - Yawning:      ~0.7+
    """
    # Three vertical distances across the mouth opening
    vertical_1 = dist.euclidean(mouth_landmarks[1], mouth_landmarks[7])  # p2 - p8
    vertical_2 = dist.euclidean(mouth_landmarks[2], mouth_landmarks[6])  # p3 - p7
    vertical_3 = dist.euclidean(mouth_landmarks[3], mouth_landmarks[5])  # p4 - p6

    # Horizontal distance (mouth width)
    horizontal = dist.euclidean(mouth_landmarks[0], mouth_landmarks[4])  # p1 - p5

    # Guard against division by zero
    if horizontal == 0:
        return 0.0

    # Calculate MAR
    mar = (vertical_1 + vertical_2 + vertical_3) / (2.0 * horizontal)
    return mar
