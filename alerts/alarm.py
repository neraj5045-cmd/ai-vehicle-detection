"""
alarm.py — Alarm Sound System
===============================
Handles alarm playback for drowsiness alerts using pygame.
Generates a default alarm tone programmatically if no .wav file exists.

Features:
  - Non-blocking audio playback (doesn't freeze the main loop)
  - Looping alarm that plays until explicitly stopped
  - Graceful fallback if pygame is unavailable
  - Auto-generates alarm.wav if missing
"""

import os
import numpy as np
from utils.config import ALARM_SOUND_PATH, ALARM_VOLUME

# Track whether pygame is available
_PYGAME_AVAILABLE = False
_mixer_initialized = False

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    print("[WARNING] pygame not installed. Alarm sound will be disabled.")
    print("         Install with: pip install pygame")


def generate_alarm_wav(filepath, duration=1.5, sample_rate=44100):
    """
    Generate a simple alarm tone and save it as a WAV file.

    Creates a two-tone alternating beep pattern that is attention-grabbing
    but not obnoxious.

    Args:
        filepath (str):     Output WAV file path.
        duration (float):   Duration of the alarm in seconds.
        sample_rate (int):  Audio sample rate.
    """
    import wave
    import struct

    # Generate alternating two-tone beep
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # Tone 1: 800 Hz for first half, Tone 2: 1000 Hz for second half
    # Repeat this pattern
    freq1, freq2 = 800, 1000
    beep_length = 0.15  # seconds per beep
    samples_per_beep = int(sample_rate * beep_length)

    signal = np.zeros(len(t))
    for i in range(len(t)):
        cycle_pos = i % (samples_per_beep * 2)
        if cycle_pos < samples_per_beep:
            signal[i] = 0.5 * np.sin(2 * np.pi * freq1 * t[i])
        else:
            signal[i] = 0.5 * np.sin(2 * np.pi * freq2 * t[i])

    # Apply envelope to avoid clicks
    attack = int(0.01 * sample_rate)
    for i in range(min(attack, len(signal))):
        signal[i] *= i / attack
    for i in range(min(attack, len(signal))):
        signal[-(i + 1)] *= i / attack

    # Convert to 16-bit PCM
    signal = (signal * 32767).astype(np.int16)

    # Write WAV file
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with wave.open(filepath, "w") as wav_file:
        wav_file.setnchannels(1)       # Mono
        wav_file.setsampwidth(2)       # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(signal.tobytes())

    print(f"[INFO] Generated alarm sound: {filepath}")


class AlarmSystem:
    """
    Manages alarm sound playback for drowsiness alerts.

    Usage:
        alarm = AlarmSystem()
        alarm.start()   # Begin playing alarm (loops)
        alarm.stop()    # Stop the alarm
    """

    def __init__(self, sound_path=ALARM_SOUND_PATH, volume=ALARM_VOLUME, enabled=True):
        """
        Initialize the alarm system.

        Args:
            sound_path (str): Path to the alarm .wav file.
            volume (float):   Playback volume (0.0 – 1.0).
            enabled (bool):   Whether alarm is active.
        """
        global _mixer_initialized

        self.enabled = enabled and _PYGAME_AVAILABLE
        self.sound_path = sound_path
        self.volume = volume
        self.playing = False
        self._sound = None

        if not self.enabled:
            return

        # Initialize pygame mixer if not already done
        if not _mixer_initialized:
            try:
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                _mixer_initialized = True
            except Exception as e:
                print(f"[WARNING] Could not initialize audio mixer: {e}")
                self.enabled = False
                return

        # Generate alarm sound if it doesn't exist
        if not os.path.isfile(self.sound_path):
            print(f"[INFO] Alarm file not found. Generating default alarm...")
            try:
                generate_alarm_wav(self.sound_path)
            except Exception as e:
                print(f"[WARNING] Could not generate alarm sound: {e}")
                self.enabled = False
                return

        # Load the sound
        try:
            self._sound = pygame.mixer.Sound(self.sound_path)
            self._sound.set_volume(self.volume)
        except Exception as e:
            print(f"[WARNING] Could not load alarm sound: {e}")
            self.enabled = False

    def start(self):
        """Start playing the alarm sound on loop."""
        if not self.enabled or self._sound is None:
            return

        if not self.playing:
            try:
                self._sound.play(loops=-1)  # -1 = infinite loop
                self.playing = True
            except Exception as e:
                print(f"[WARNING] Could not play alarm: {e}")

    def stop(self):
        """Stop the alarm sound."""
        if not self.enabled or self._sound is None:
            return

        if self.playing:
            try:
                self._sound.stop()
                self.playing = False
            except Exception as e:
                print(f"[WARNING] Could not stop alarm: {e}")

    def set_volume(self, volume):
        """Set alarm volume (0.0 – 1.0)."""
        self.volume = max(0.0, min(1.0, volume))
        if self._sound is not None:
            self._sound.set_volume(self.volume)

    def cleanup(self):
        """Clean up audio resources."""
        self.stop()
        if _PYGAME_AVAILABLE and _mixer_initialized:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
