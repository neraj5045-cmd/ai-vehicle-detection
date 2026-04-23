"""
logger.py — Drowsiness Event Logger
====================================
Records drowsiness events (eye closure, yawning, head nodding) to a CSV file
with timestamps, event types, and measured values for later analysis.
"""

import os
import csv
import datetime
from utils.config import LOG_DIR, LOG_FILE, LOGGING_ENABLED


class DrowsinessLogger:
    """
    Logs drowsiness events to a CSV file.
    
    Each event record includes:
      - timestamp:  ISO 8601 datetime of the event
      - event_type: "DROWSY", "YAWN", "HEAD_NOD", "BLINK"
      - ear_value:  Eye Aspect Ratio at time of event
      - mar_value:  Mouth Aspect Ratio at time of event
      - duration:   Duration of the event in seconds (if applicable)
      - details:    Additional info (e.g., blink count)
    """

    # CSV column headers
    HEADERS = ["timestamp", "event_type", "ear_value", "mar_value", "duration", "details"]

    def __init__(self, enabled=LOGGING_ENABLED, log_file=LOG_FILE):
        """
        Initialize the logger.

        Args:
            enabled (bool): Whether logging is active.
            log_file (str): Path to the CSV log file.
        """
        self.enabled = enabled
        self.log_file = log_file

        if self.enabled:
            self._ensure_log_directory()
            self._ensure_csv_headers()

    def _ensure_log_directory(self):
        """Create the log directory if it doesn't exist."""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

    def _ensure_csv_headers(self):
        """Write CSV headers if the log file is new or empty."""
        if not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0:
            try:
                with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(self.HEADERS)
            except IOError as e:
                print(f"[WARNING] Could not create log file: {e}")
                self.enabled = False

    def log_event(self, event_type, ear_value=0.0, mar_value=0.0, duration=0.0, details=""):
        """
        Write a single event row to the CSV log.

        Args:
            event_type (str): Type of event — "DROWSY", "YAWN", "HEAD_NOD", "BLINK".
            ear_value (float): EAR reading at event time.
            mar_value (float): MAR reading at event time.
            duration (float): Duration of the event in seconds.
            details (str): Any additional information.
        """
        if not self.enabled:
            return

        timestamp = datetime.datetime.now().isoformat()
        row = [timestamp, event_type, f"{ear_value:.4f}", f"{mar_value:.4f}", f"{duration:.2f}", details]

        try:
            with open(self.log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row)
        except IOError as e:
            print(f"[WARNING] Could not write to log file: {e}")

    def log_drowsy(self, ear_value, duration=0.0):
        """Convenience: log a drowsiness event."""
        self.log_event("DROWSY", ear_value=ear_value, duration=duration,
                       details="Eyes closed for extended period")

    def log_yawn(self, mar_value, duration=0.0):
        """Convenience: log a yawning event."""
        self.log_event("YAWN", mar_value=mar_value, duration=duration,
                       details="Mouth open — yawn detected")

    def log_head_nod(self, duration=0.0):
        """Convenience: log a head nod event."""
        self.log_event("HEAD_NOD", duration=duration,
                       details="Head pitch exceeded threshold")

    def log_blink(self, ear_value, blink_count=0):
        """Convenience: log a blink event."""
        self.log_event("BLINK", ear_value=ear_value,
                       details=f"Total blinks: {blink_count}")
