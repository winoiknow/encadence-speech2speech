# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Finds where speech begins and ends from one score per piece of audio.

See docs/SPEECH_DETECTION.md.
"""

from __future__ import annotations

import numpy as np

# How far below the speech threshold a score has to be to count as quiet.
QUIET_MARGIN = 0.15

_NOTHING = np.zeros(0, dtype=np.float32)


class SpeechSegmenter:
    """Cuts a stream of scored audio into stretches of speech."""

    def __init__(self, threshold: float, pause_samples: float, lead_in_samples: int) -> None:
        self.threshold = threshold
        self.pause_samples = pause_samples
        self._lead_in_samples = lead_in_samples
        self.reset()

    def reset(self) -> None:
        self._lead_in = _NOTHING
        self._close()

    def _close(self) -> None:
        self.in_speech = False
        self.samples_since_start = 0
        self._speech: list[np.ndarray] = []
        self._paused_for: int | None = None  # samples since the first quiet piece ended

    def feed(self, score: float, audio: np.ndarray) -> np.ndarray | None:
        """Add one piece. Returns the whole stretch of speech if it ended here."""
        is_speech = score >= self.threshold
        if not self.in_speech:
            if not is_speech:
                self._keep_as_lead_in(audio)
                return None
            self.in_speech = True
            self._speech.append(self._lead_in)
            self._lead_in = _NOTHING

        self._speech.append(audio)
        self.samples_since_start += audio.size
        if is_speech:
            self._paused_for = None
            return None

        is_quiet = score < self.threshold - QUIET_MARGIN
        if self._paused_for is not None:
            self._paused_for += audio.size
        elif is_quiet:
            self._paused_for = 0
        if not is_quiet or self._paused_for is None or self._paused_for < self.pause_samples:
            return None

        stretch = np.concatenate(self._speech)
        self._close()
        return stretch

    def _keep_as_lead_in(self, audio: np.ndarray) -> None:
        if self._lead_in_samples > 0:
            self._lead_in = np.concatenate([self._lead_in, audio])[-self._lead_in_samples :]
