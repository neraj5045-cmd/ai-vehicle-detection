"""
drowsiness_monitor.py — Drowsiness State Machine
==================================================
Tracks consecutive frames of eye closure, yawning, and head nodding
to determine when to trigger drowsiness alerts. Combines multiple
signals for robust detection.

State Machine:
    AWAKE → (EAR < threshold for N frames) → DROWSY
    AWAKE → (MAR > threshold for N frames) → YAWNING
    AWAKE → (pitch > threshold for N frames) → HEAD_NOD
    DROWSY/YAWNING/HEAD_NOD → (condition clears) → AWAKE
"""

import time
from utils.config import (
    EAR_THRESHOLD, EAR_CONSEC_FRAMES,
    MAR_THRESHOLD, MAR_CONSEC_FRAMES,
    HEAD_NOD_PITCH_THRESHOLD, HEAD_NOD_CONSEC_FRAMES
)


class DrowsinessMonitor:
    """
    Monitors facial metrics frame-by-frame and detects drowsiness.

    Tracks:
      - Consecutive frames with low EAR (eyes closing)
      - Consecutive frames with high MAR (yawning)
      - Consecutive frames with high pitch (head nodding)
      - Blink counting (short EAR dips)
      - Multi-signal drowsiness scoring
    """

    # Status constants
    STATUS_AWAKE = "AWAKE"
    STATUS_DROWSY = "DROWSY"
    STATUS_YAWNING = "YAWNING"
    STATUS_HEAD_NOD = "HEAD_NOD"

    def __init__(self, ear_threshold=EAR_THRESHOLD, ear_consec_frames=EAR_CONSEC_FRAMES,
                 mar_threshold=MAR_THRESHOLD, mar_consec_frames=MAR_CONSEC_FRAMES,
                 head_nod_threshold=HEAD_NOD_PITCH_THRESHOLD,
                 head_nod_consec_frames=HEAD_NOD_CONSEC_FRAMES):
        """
        Initialize the drowsiness monitor with configurable thresholds.

        Args:
            ear_threshold:        EAR value below which eyes are "closed".
            ear_consec_frames:    Frames of closure before alert triggers.
            mar_threshold:        MAR value above which mouth is "yawning".
            mar_consec_frames:    Frames of yawning before alert triggers.
            head_nod_threshold:   Pitch angle (degrees) for head nod detection.
            head_nod_consec_frames: Frames of nodding before alert triggers.
        """
        # Thresholds
        self.ear_threshold = ear_threshold
        self.ear_consec_frames = ear_consec_frames
        self.mar_threshold = mar_threshold
        self.mar_consec_frames = mar_consec_frames
        self.head_nod_threshold = head_nod_threshold
        self.head_nod_consec_frames = head_nod_consec_frames

        # Frame counters
        self._ear_counter = 0        # Consecutive frames with low EAR
        self._mar_counter = 0        # Consecutive frames with high MAR
        self._nod_counter = 0        # Consecutive frames with head nod

        # Blink tracking
        self._blink_counter = 0      # Total blinks counted
        self._was_eye_closed = False # Was the eye closed in the previous frame?

        # Event tracking
        self._drowsy_start_time = None
        self._yawn_start_time = None
        self._nod_start_time = None

        # Current status
        self.status = self.STATUS_AWAKE
        self.is_drowsy = False
        self.is_yawning = False
        self.is_nodding = False

        # Drowsiness score (0.0 = fully awake, 1.0 = very drowsy)
        self.drowsiness_score = 0.0

    def update(self, ear, mar=0.0, pitch=0.0):
        """
        Process a new frame's metrics and update the drowsiness state.

        This is the main method called every frame. It updates all
        counters and determines the current status.

        Args:
            ear (float):   Current Eye Aspect Ratio.
            mar (float):   Current Mouth Aspect Ratio.
            pitch (float): Current head pitch angle in degrees.

        Returns:
            dict: Status report with keys:
                - status: Current status string
                - is_drowsy: Boolean
                - is_yawning: Boolean
                - is_nodding: Boolean
                - blink_count: Total blinks
                - drowsiness_score: 0.0 – 1.0
                - ear_counter: Current EAR frame counter
                - mar_counter: Current MAR frame counter
        """
        # ── Update EAR tracking ──────────────────────────────────────
        self._update_ear(ear)

        # ── Update MAR tracking ──────────────────────────────────────
        self._update_mar(mar)

        # ── Update head pose tracking ────────────────────────────────
        self._update_head_pose(pitch)

        # ── Calculate composite drowsiness score ─────────────────────
        self._update_drowsiness_score()

        # ── Determine overall status ─────────────────────────────────
        if self.is_drowsy:
            self.status = self.STATUS_DROWSY
        elif self.is_yawning:
            self.status = self.STATUS_YAWNING
        elif self.is_nodding:
            self.status = self.STATUS_HEAD_NOD
        else:
            self.status = self.STATUS_AWAKE

        return self.get_report()

    def _update_ear(self, ear):
        """Update eye closure tracking and blink counting."""
        if ear < self.ear_threshold:
            self._ear_counter += 1
            if not self._was_eye_closed:
                self._was_eye_closed = True
                self._drowsy_start_time = time.time()

            # Check if drowsy (eyes closed long enough)
            if self._ear_counter >= self.ear_consec_frames:
                self.is_drowsy = True
        else:
            # Eyes opened — check if this was a blink
            if self._was_eye_closed and self._ear_counter < self.ear_consec_frames:
                # Short closure = blink (not drowsiness)
                self._blink_counter += 1

            self._ear_counter = 0
            self._was_eye_closed = False
            self.is_drowsy = False
            self._drowsy_start_time = None

    def _update_mar(self, mar):
        """Update yawning detection."""
        if mar > self.mar_threshold:
            self._mar_counter += 1
            if self._yawn_start_time is None:
                self._yawn_start_time = time.time()

            if self._mar_counter >= self.mar_consec_frames:
                self.is_yawning = True
        else:
            self._mar_counter = 0
            self.is_yawning = False
            self._yawn_start_time = None

    def _update_head_pose(self, pitch):
        """Update head nod detection."""
        if abs(pitch) > self.head_nod_threshold:
            self._nod_counter += 1
            if self._nod_start_time is None:
                self._nod_start_time = time.time()

            if self._nod_counter >= self.head_nod_consec_frames:
                self.is_nodding = True
        else:
            self._nod_counter = 0
            self.is_nodding = False
            self._nod_start_time = None

    def _update_drowsiness_score(self):
        """
        Calculate a composite drowsiness score (0.0 – 1.0).

        The score combines EAR, MAR, and head pose signals:
          - EAR closure contributes up to 0.5
          - MAR yawning contributes up to 0.3
          - Head nodding contributes up to 0.2
        """
        ear_score = min(self._ear_counter / max(self.ear_consec_frames, 1), 1.0) * 0.5
        mar_score = min(self._mar_counter / max(self.mar_consec_frames, 1), 1.0) * 0.3
        nod_score = min(self._nod_counter / max(self.head_nod_consec_frames, 1), 1.0) * 0.2

        self.drowsiness_score = ear_score + mar_score + nod_score

    def get_report(self):
        """
        Get the current status report.

        Returns:
            dict: Complete status information.
        """
        return {
            "status": self.status,
            "is_drowsy": self.is_drowsy,
            "is_yawning": self.is_yawning,
            "is_nodding": self.is_nodding,
            "blink_count": self._blink_counter,
            "drowsiness_score": self.drowsiness_score,
            "ear_counter": self._ear_counter,
            "mar_counter": self._mar_counter,
            "nod_counter": self._nod_counter,
        }

    def get_drowsy_duration(self):
        """Get how long the current drowsy episode has lasted (seconds)."""
        if self._drowsy_start_time and self.is_drowsy:
            return time.time() - self._drowsy_start_time
        return 0.0

    def get_yawn_duration(self):
        """Get how long the current yawn has lasted (seconds)."""
        if self._yawn_start_time and self.is_yawning:
            return time.time() - self._yawn_start_time
        return 0.0

    @property
    def blink_count(self):
        """Total blink count."""
        return self._blink_counter

    def reset(self):
        """Reset all counters and state to initial values."""
        self._ear_counter = 0
        self._mar_counter = 0
        self._nod_counter = 0
        self._blink_counter = 0
        self._was_eye_closed = False
        self._drowsy_start_time = None
        self._yawn_start_time = None
        self._nod_start_time = None
        self.status = self.STATUS_AWAKE
        self.is_drowsy = False
        self.is_yawning = False
        self.is_nodding = False
        self.drowsiness_score = 0.0
