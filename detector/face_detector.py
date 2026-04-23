"""
face_detector.py — Face Detection & Landmark Extraction
========================================================
Uses dlib's HOG-based frontal face detector and the 68-point facial
landmark predictor to locate faces and extract landmark coordinates.
"""

import os
import sys
import numpy as np
import dlib
from imutils import face_utils
from utils.config import SHAPE_PREDICTOR_PATH


class FaceDetector:
    """
    Detects faces in video frames and extracts 68 facial landmarks.

    This class wraps dlib's face detector and shape predictor into
    a clean interface with:
      - Face detection (returns list of bounding rectangles)
      - Landmark extraction (returns 68 (x, y) coordinates)
      - Convenience methods to extract eye and mouth regions
    """

    def __init__(self, predictor_path=SHAPE_PREDICTOR_PATH):
        """
        Initialize the face detector and landmark predictor.

        Args:
            predictor_path (str): Path to the dlib shape predictor .dat file.

        Raises:
            FileNotFoundError: If the shape predictor file is missing.
        """
        # Validate that the model file exists
        if not os.path.isfile(predictor_path):
            raise FileNotFoundError(
                f"\n{'='*60}\n"
                f"MISSING MODEL FILE\n"
                f"{'='*60}\n"
                f"Could not find: {predictor_path}\n\n"
                f"Please download 'shape_predictor_68_face_landmarks.dat' from:\n"
                f"  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2\n\n"
                f"Steps:\n"
                f"  1. Download the .bz2 file from the URL above\n"
                f"  2. Extract it (use 7-Zip on Windows or bunzip2 on Linux/Mac)\n"
                f"  3. Place 'shape_predictor_68_face_landmarks.dat' in:\n"
                f"     {os.path.dirname(predictor_path)}/\n"
                f"{'='*60}"
            )

        # Initialize dlib's HOG-based face detector
        # This is faster than CNN-based but still accurate for frontal faces
        self.detector = dlib.get_frontal_face_detector()

        # Initialize the facial landmark predictor
        self.predictor = dlib.shape_predictor(predictor_path)

        # Pre-compute landmark index slices for each facial feature
        # Using imutils' FACIAL_LANDMARKS_IDXS for readability
        (self.right_eye_start, self.right_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        (self.left_eye_start, self.left_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (self.mouth_start, self.mouth_end) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

    def detect_faces(self, gray_frame):
        """
        Detect all faces in a grayscale frame.

        Args:
            gray_frame: Grayscale image (numpy array).

        Returns:
            list: List of dlib.rectangle objects, one per detected face.
        """
        # The second parameter (1) is the upsample count — higher values
        # find smaller faces but are slower. 0 is fastest for real-time.
        return self.detector(gray_frame, 0)

    def get_landmarks(self, gray_frame, face_rect):
        """
        Extract 68 facial landmarks for a given face rectangle.

        Args:
            gray_frame:  Grayscale image.
            face_rect:   dlib.rectangle bounding the face.

        Returns:
            np.ndarray: Array of shape (68, 2) with (x, y) coordinates.
        """
        shape = self.predictor(gray_frame, face_rect)
        return face_utils.shape_to_np(shape)

    def get_eye_landmarks(self, landmarks):
        """
        Extract left and right eye landmark coordinates.

        Args:
            landmarks: Full 68-point landmarks array.

        Returns:
            tuple: (left_eye, right_eye) — each a numpy array of 6 points.
        """
        left_eye = landmarks[self.left_eye_start:self.left_eye_end]
        right_eye = landmarks[self.right_eye_start:self.right_eye_end]
        return left_eye, right_eye

    def get_mouth_landmarks(self, landmarks):
        """
        Extract mouth landmark coordinates.

        Args:
            landmarks: Full 68-point landmarks array.

        Returns:
            np.ndarray: Mouth landmark points (20 points).
        """
        return landmarks[self.mouth_start:self.mouth_end]

    def get_inner_mouth_landmarks(self, landmarks):
        """
        Extract inner mouth landmarks for MAR calculation.
        Inner mouth points: indices 60–67 (8 points).

        Args:
            landmarks: Full 68-point landmarks array.

        Returns:
            np.ndarray: Inner mouth landmark points (8 points).
        """
        return landmarks[60:68]
