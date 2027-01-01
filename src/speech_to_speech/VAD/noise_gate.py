# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Keeps background noise and the assistant's own echo away from speech detection.

See docs/SPEECH_DETECTION.md.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def loudness(pcm: np.ndarray) -> float:
    """RMS level of int16 audio."""
    return float(np.sqrt(np.mean(np.square(pcm, dtype=np.float32)))) if pcm.size else 0.0


class NoiseGate:
    def __init__(self, level: float, echo_level: float, sustain_min: int, sustain_window: int) -> None:
        self._level = level
        self._echo_level = echo_level
        self._sustain_min = max(1, sustain_min)
        self._recent: deque[bool] = deque(maxlen=max(self._sustain_min, sustain_window))
        # What the last piece measured, for the DEBUG_MODE log.
        self.last_loudness = 0.0
        self.last_was_loud = False

    def reset(self) -> None:
        self._recent.clear()

    def lets_through(self, original: np.ndarray, cleaned: np.ndarray, assistant_speaking: bool) -> bool:
        level = self._echo_level if assistant_speaking else self._level
        self.last_loudness = loudness(cleaned if assistant_speaking else original)
        self.last_was_loud = level <= 0 or self.last_loudness >= level
        if not assistant_speaking:
            self._recent.clear()
            return self.last_was_loud
        if level <= 0:
            return True
        self._recent.append(self.last_was_loud)
        return self.last_was_loud and sum(self._recent) >= self._sustain_min
