"""
head_pose.py — Head Pose Estimation
=====================================
Estimates 3D head orientation (pitch, yaw, roll) from 2D facial landmarks
using OpenCV's solvePnP. Detects head nodding when the pitch angle
exceeds a configurable threshold — a sign of falling asleep.

Method:
  1. Define a 3D model of key facial points (generic human face proportions).
  2. Map corresponding 2D image points from dlib landmarks.
  3. Use solvePnP to find the rotation/translation that maps 3D → 2D.
  4. Decompose the rotation into Euler angles (pitch, yaw, roll).
"""

import numpy as np
import cv2
from utils.config import HEAD_NOD_PITCH_THRESHOLD


# ─────────────────────────────────────────────────────────────────────
# 3D MODEL POINTS — Generic face proportions
# ─────────────────────────────────────────────────────────────────────
# These 6 points correspond to specific dlib landmark indices:
#   Nose tip      → index 30
#   Chin          → index 8
#   Left eye corner  → index 36
#   Right eye corner → index 45
#   Left mouth corner  → index 48
#   Right mouth corner → index 54

MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),            # Nose tip
    (0.0, -330.0, -65.0),       # Chin
    (-225.0, 170.0, -135.0),    # Left eye left corner
    (225.0, 170.0, -135.0),     # Right eye right corner
    (-150.0, -150.0, -125.0),   # Left mouth corner
    (150.0, -150.0, -125.0),    # Right mouth corner
], dtype=np.float64)

# Corresponding dlib 68-landmark indices
LANDMARK_INDICES = [30, 8, 36, 45, 48, 54]


class HeadPoseEstimator:
    """
    Estimates head pose (pitch, yaw, roll) from facial landmarks.

    Uses the Perspective-n-Point (PnP) algorithm to estimate
    the 3D rotation of the head relative to the camera.
    """

    def __init__(self, frame_width=640, frame_height=480):
        """
        Initialize the head pose estimator with camera intrinsics.

        Args:
            frame_width:  Width of the video frame.
            frame_height: Height of the video frame.
        """
        # Approximate camera matrix (assuming no lens distortion)
        # Focal length is approximated as the frame width
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)

        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        # Assuming no lens distortion
        self.dist_coeffs = np.zeros((4, 1))

        # Store the last known rotation vector for iterative solving
        self._prev_rvec = None
        self._prev_tvec = None

    def estimate_pose(self, landmarks):
        """
        Estimate head pose angles from 68 facial landmarks.

        Args:
            landmarks (np.ndarray): Array of shape (68, 2).

        Returns:
            tuple: (pitch, yaw, roll) in degrees.
                   - pitch: nodding up/down (positive = looking up)
                   - yaw:   turning left/right
                   - roll:  tilting head sideways
                   Returns (0, 0, 0) if estimation fails.
        """
        # Extract the 6 key 2D image points
        image_points = np.array([
            landmarks[idx] for idx in LANDMARK_INDICES
        ], dtype=np.float64)

        # Solve PnP to get rotation and translation vectors
        try:
            if self._prev_rvec is not None:
                # Use previous solution as initial guess for faster convergence
                success, rvec, tvec = cv2.solvePnP(
                    MODEL_POINTS_3D, image_points,
                    self.camera_matrix, self.dist_coeffs,
                    rvec=self._prev_rvec.copy(),
                    tvec=self._prev_tvec.copy(),
                    useExtrinsicGuess=True
                )
            else:
                success, rvec, tvec = cv2.solvePnP(
                    MODEL_POINTS_3D, image_points,
                    self.camera_matrix, self.dist_coeffs
                )

            if not success:
                return (0.0, 0.0, 0.0)

            # Cache for next frame
            self._prev_rvec = rvec
            self._prev_tvec = tvec

            # Convert rotation vector to rotation matrix
            rotation_matrix, _ = cv2.Rodrigues(rvec)

            # Decompose rotation matrix to Euler angles
            pitch, yaw, roll = self._rotation_matrix_to_euler(rotation_matrix)

            return (pitch, yaw, roll)

        except cv2.error:
            return (0.0, 0.0, 0.0)

    def is_nodding(self, landmarks):
        """
        Check if the head is nodding (pitch exceeds threshold).

        A nod indicates the head is dropping forward — a sign
        of falling asleep while sitting.

        Args:
            landmarks (np.ndarray): 68 facial landmark points.

        Returns:
            tuple: (is_nodding: bool, pitch: float)
        """
        pitch, yaw, roll = self.estimate_pose(landmarks)
        return (abs(pitch) > HEAD_NOD_PITCH_THRESHOLD, pitch)

    @staticmethod
    def _rotation_matrix_to_euler(rotation_matrix):
        """
        Convert a 3x3 rotation matrix to Euler angles (pitch, yaw, roll).

        Uses the decomposition for the ZYX rotation order.

        Args:
            rotation_matrix: 3x3 numpy rotation matrix.

        Returns:
            tuple: (pitch, yaw, roll) in degrees.
        """
        sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)

        singular = sy < 1e-6

        if not singular:
            pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = 0

        # Convert radians to degrees
        return (
            np.degrees(pitch),
            np.degrees(yaw),
            np.degrees(roll)
        )

    def draw_pose_axes(self, frame, landmarks, axis_length=50):
        """
        Draw 3D pose axes on the frame for visualization.

        Args:
            frame:       The video frame.
            landmarks:   68 facial landmark points.
            axis_length: Length of the drawn axes in pixels.
        """
        image_points = np.array([
            landmarks[idx] for idx in LANDMARK_INDICES
        ], dtype=np.float64)

        try:
            success, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS_3D, image_points,
                self.camera_matrix, self.dist_coeffs
            )

            if not success:
                return

            # Project 3D axes onto 2D image
            axis_points_3d = np.float64([
                [axis_length, 0, 0],   # X axis (red)
                [0, axis_length, 0],   # Y axis (green)
                [0, 0, axis_length],   # Z axis (blue)
            ])

            nose_point = tuple(landmarks[30].astype(int))
            projected, _ = cv2.projectPoints(
                axis_points_3d, rvec, tvec,
                self.camera_matrix, self.dist_coeffs
            )

            # Draw axes
            p_x = tuple(projected[0].ravel().astype(int))
            p_y = tuple(projected[1].ravel().astype(int))
            p_z = tuple(projected[2].ravel().astype(int))

            cv2.line(frame, nose_point, p_x, (0, 0, 255), 2)  # X - Red
            cv2.line(frame, nose_point, p_y, (0, 255, 0), 2)  # Y - Green
            cv2.line(frame, nose_point, p_z, (255, 0, 0), 2)  # Z - Blue

        except cv2.error:
            pass
