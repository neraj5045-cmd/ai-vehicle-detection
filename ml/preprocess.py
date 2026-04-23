"""
preprocess.py — Dataset Preprocessing Utilities
=================================================
Provides functions to extract features from facial landmark data
for training the eye state classifier.

This module can work with:
  1. Synthetic data (generated programmatically for demo purposes)
  2. Real datasets (e.g., CEW, ZJU, MRL Eye Dataset) if available
"""

import numpy as np
from scipy.spatial import distance as dist


def extract_eye_features(left_eye, right_eye):
    """
    Extract a feature vector from eye landmarks.

    Features:
      1. Average EAR
      2. Left eye EAR
      3. Right eye EAR
      4. EAR difference (asymmetry)
      5. Left eye width-to-height ratio
      6. Right eye width-to-height ratio

    Args:
        left_eye (np.ndarray):  Left eye landmarks (6, 2).
        right_eye (np.ndarray): Right eye landmarks (6, 2).

    Returns:
        np.ndarray: Feature vector of shape (6,).
    """
    def ear(eye):
        v1 = dist.euclidean(eye[1], eye[5])
        v2 = dist.euclidean(eye[2], eye[4])
        h = dist.euclidean(eye[0], eye[3])
        return (v1 + v2) / (2.0 * max(h, 1e-6))

    def wh_ratio(eye):
        w = np.linalg.norm(eye[0] - eye[3])
        h = (np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])) / 2.0
        return w / max(h, 1e-6)

    ear_l = ear(left_eye)
    ear_r = ear(right_eye)
    avg_ear = (ear_l + ear_r) / 2.0
    ear_diff = abs(ear_l - ear_r)
    wh_l = wh_ratio(left_eye)
    wh_r = wh_ratio(right_eye)

    return np.array([avg_ear, ear_l, ear_r, ear_diff, wh_l, wh_r])


def generate_synthetic_dataset(n_samples=2000, random_state=42):
    """
    Generate a synthetic dataset for eye state classification.

    This creates realistic feature distributions based on known
    EAR characteristics:
      - Open eyes:   EAR ~ Normal(0.30, 0.04)
      - Closed eyes: EAR ~ Normal(0.15, 0.03)

    This is useful for demonstration and testing when a real
    labeled dataset is not available.

    Args:
        n_samples (int):   Total number of samples to generate.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (X, y) where
            X is np.ndarray of shape (n_samples, 6) — features
            y is np.ndarray of shape (n_samples,) — labels (0=open, 1=closed)
    """
    np.random.seed(random_state)
    n_half = n_samples // 2

    # ── Open eye samples ─────────────────────────────────────────
    open_ear = np.random.normal(0.30, 0.04, n_half).clip(0.18, 0.45)
    open_ear_l = open_ear + np.random.normal(0, 0.015, n_half)
    open_ear_r = open_ear + np.random.normal(0, 0.015, n_half)
    open_ear_diff = np.abs(open_ear_l - open_ear_r)
    open_wh_l = np.random.normal(3.5, 0.5, n_half).clip(2.0, 6.0)
    open_wh_r = open_wh_l + np.random.normal(0, 0.3, n_half)

    X_open = np.column_stack([open_ear, open_ear_l, open_ear_r,
                               open_ear_diff, open_wh_l, open_wh_r])
    y_open = np.zeros(n_half)

    # ── Closed eye samples ───────────────────────────────────────
    closed_ear = np.random.normal(0.15, 0.03, n_half).clip(0.02, 0.22)
    closed_ear_l = closed_ear + np.random.normal(0, 0.01, n_half)
    closed_ear_r = closed_ear + np.random.normal(0, 0.01, n_half)
    closed_ear_diff = np.abs(closed_ear_l - closed_ear_r)
    closed_wh_l = np.random.normal(6.0, 1.0, n_half).clip(3.5, 12.0)
    closed_wh_r = closed_wh_l + np.random.normal(0, 0.5, n_half)

    X_closed = np.column_stack([closed_ear, closed_ear_l, closed_ear_r,
                                 closed_ear_diff, closed_wh_l, closed_wh_r])
    y_closed = np.ones(n_half)

    # Combine and shuffle
    X = np.vstack([X_open, X_closed])
    y = np.concatenate([y_open, y_closed])

    shuffle_idx = np.random.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]


def get_feature_names():
    """Return human-readable names for each feature."""
    return [
        "avg_ear",
        "left_ear",
        "right_ear",
        "ear_asymmetry",
        "left_wh_ratio",
        "right_wh_ratio",
    ]
