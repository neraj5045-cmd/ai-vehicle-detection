"""
ml_classifier.py — ML-Based Eye State Classifier
==================================================
Wraps a trained scikit-learn model for binary eye state classification
(open vs. closed). Provides a predict method that takes geometric
features extracted from facial landmarks.

This serves as an enhancement to the rule-based EAR threshold approach,
potentially improving accuracy across diverse face shapes and lighting.
"""

import os
import pickle
import numpy as np
from utils.config import ML_MODEL_PATH


class EyeStateClassifier:
    """
    Machine learning classifier for eye state detection.

    Uses a pre-trained model (SVM or Random Forest) loaded from disk.
    Falls back to rule-based EAR if the model file is not found.

    Features used:
      - EAR (Eye Aspect Ratio)
      - Left eye EAR
      - Right eye EAR
      - EAR variance between eyes
      - Eye width-to-height ratio
      - Pupil aspect ratio approximation
    """

    def __init__(self, model_path=ML_MODEL_PATH):
        """
        Load the trained model from disk.

        Args:
            model_path (str): Path to the pickled sklearn model.
        """
        self.model = None
        self.model_loaded = False

        if os.path.isfile(model_path):
            try:
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
                self.model_loaded = True
                print(f"[INFO] ML model loaded from {model_path}")
            except Exception as e:
                print(f"[WARNING] Could not load ML model: {e}")
                print("[INFO] Falling back to rule-based EAR detection.")
        else:
            print(f"[INFO] ML model not found at {model_path}")
            print("[INFO] Using rule-based EAR detection. Run ml/train_model.py to train a model.")

    def extract_features(self, left_eye, right_eye, ear_left, ear_right):
        """
        Extract a feature vector from eye landmarks and EAR values.

        Features:
          1. Average EAR
          2. Left eye EAR
          3. Right eye EAR
          4. EAR difference (asymmetry indicator)
          5. Left eye width-to-height ratio
          6. Right eye width-to-height ratio

        Args:
            left_eye (np.ndarray):   Left eye landmarks (6, 2).
            right_eye (np.ndarray):  Right eye landmarks (6, 2).
            ear_left (float):        Left eye EAR.
            ear_right (float):       Right eye EAR.

        Returns:
            np.ndarray: Feature vector of shape (1, 6).
        """
        avg_ear = (ear_left + ear_right) / 2.0
        ear_diff = abs(ear_left - ear_right)

        # Width-to-height ratio for each eye
        def eye_wh_ratio(eye):
            width = np.linalg.norm(eye[0] - eye[3])
            height = (np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])) / 2.0
            return width / max(height, 1e-6)

        left_wh = eye_wh_ratio(left_eye)
        right_wh = eye_wh_ratio(right_eye)

        features = np.array([[avg_ear, ear_left, ear_right, ear_diff, left_wh, right_wh]])
        return features

    def predict(self, left_eye, right_eye, ear_left, ear_right, ear_threshold=0.25):
        """
        Predict whether eyes are open or closed.

        If the ML model is loaded, uses it for prediction.
        Otherwise, falls back to simple EAR threshold comparison.

        Args:
            left_eye:      Left eye landmarks.
            right_eye:     Right eye landmarks.
            ear_left:      Left eye EAR.
            ear_right:     Right eye EAR.
            ear_threshold: Fallback EAR threshold (if no ML model).

        Returns:
            tuple: (prediction: str, confidence: float)
                   prediction is "open" or "closed"
                   confidence is 0.0 – 1.0
        """
        if self.model_loaded and self.model is not None:
            features = self.extract_features(left_eye, right_eye, ear_left, ear_right)

            try:
                prediction = self.model.predict(features)[0]

                # Get probability if the model supports it
                if hasattr(self.model, "predict_proba"):
                    proba = self.model.predict_proba(features)[0]
                    confidence = max(proba)
                else:
                    confidence = 0.9  # Default confidence for models without predict_proba

                label = "closed" if prediction == 1 else "open"
                return (label, confidence)
            except Exception:
                pass  # Fall through to rule-based

        # Fallback: rule-based EAR threshold
        avg_ear = (ear_left + ear_right) / 2.0
        if avg_ear < ear_threshold:
            confidence = 1.0 - (avg_ear / ear_threshold)
            return ("closed", min(confidence, 1.0))
        else:
            confidence = min(avg_ear / 0.35, 1.0)
            return ("open", confidence)

    def is_available(self):
        """Check if the ML model is loaded and ready."""
        return self.model_loaded
