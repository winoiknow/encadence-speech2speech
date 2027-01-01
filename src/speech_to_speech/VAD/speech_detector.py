# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Turns microphone audio into turns of speech. See docs/SPEECH_DETECTION.md."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from queue import Queue
from threading import Event
from typing import Any

import numpy as np

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.debug import DEBUG_MODE
from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent
from speech_to_speech.pipeline.handler_types import VADIn, VADOut
from speech_to_speech.pipeline.messages import VADAudio
from speech_to_speech.pipeline.queue_types import TextEventItem
from speech_to_speech.VAD.noise_gate import NoiseGate
from speech_to_speech.VAD.segmenter import SpeechSegmenter
from speech_to_speech.VAD.silero_onnx import SileroOnnxVAD
from speech_to_speech.VAD.smart_turn import SmartTurnDetector

logger = logging.getLogger(__name__)


class SpeechDetector(BaseHandler[VADIn, VADOut]):
    """One session's speech detection: takes microphone audio, yields finished turns."""

    def setup(
        self,
        should_listen: Event,
        thresh: float = 0.6,
        sample_rate: int = 16000,
        min_silence_ms: int = 300,
        min_speech_ms: int = 500,
        max_speech_ms: float = float("inf"),
        speech_pad_ms: int = 500,
        input_rms_gate: float = 0.0,
        input_rms_gate_far: float = 400.0,
        far_sustain_min: int = 6,
        far_sustain_window: int = 12,
        turn_detection: str = "vad",
        turn_min_silence_ms: int = 300,
        turn_max_s: float = 30.0,
        turn_threshold: float = 0.5,
        turn_hold_grace_ms: int = 3000,
        smart_turn_model_path: str = "",
        text_output_queue: Queue[TextEventItem] | None = None,
        vad_model: Any = None,
        turn_detector: Any = None,
    ) -> None:
        self.should_listen = should_listen
        self.sample_rate = sample_rate
        self.min_speech_ms = min_speech_ms
        self.max_speech_ms = max_speech_ms
        self.text_output_queue = text_output_queue
        # The server loads both models once at start and hands them in; loading them here is the fallback.
        self.model = vad_model if vad_model is not None else SileroOnnxVAD()
        self.model.reset_states()
        self._gate = NoiseGate(input_rms_gate, input_rms_gate_far, far_sustain_min, far_sustain_window)

        self.turn_detector: Any = None
        self._max_turn_samples = turn_max_s * sample_rate
        self._hold_s = max(0.0, turn_hold_grace_ms / 1000)
        if (turn_detection or "vad").strip().lower() == "smart_turn":
            judge = turn_detector or SmartTurnDetector(
                smart_turn_model_path, threshold=turn_threshold, sample_rate=sample_rate
            )
            if judge.available:
                self.turn_detector = judge
                logger.info(
                    "Smart Turn decides when a turn ends: asks after %d ms, waits at most %.0f ms, longest turn %.0f s",
                    turn_min_silence_ms,
                    self._hold_s * 1000,
                    turn_max_s,
                )
            else:
                logger.warning("Smart Turn isn't available; turns end after %d ms of silence", min_silence_ms)

        self._segmenter = SpeechSegmenter(
            threshold=thresh,
            pause_samples=self._samples(min_silence_ms if self.turn_detector is None else turn_min_silence_ms),
            lead_in_samples=self._samples(speech_pad_ms),
        )
        self._client_settings: dict[str, Any] = {}
        self._debug = _DebugCounters()
        self._forget()

    def _forget(self) -> None:
        self._heard_samples = 0
        self._announced = False  # the client knows that somebody is speaking
        self._held: list[np.ndarray] = []  # speech of a turn that Smart Turn called incomplete
        self._hold_until: float | None = None

    def _samples(self, ms: float) -> int:
        return int(self.sample_rate * ms / 1000)

    def _ms(self, samples: int) -> float:
        return samples / self.sample_rate * 1000

    def _now_ms(self) -> int:
        return int(self._ms(self._heard_samples))

    # ── one piece of audio ───────────────────────────────────────────

    def process(self, item: VADIn) -> Iterator[VADOut]:
        original, cleaned, assistant_speaking, config = _unpack(item)
        self._follow_client(config)
        if DEBUG_MODE:
            self._debug.arrived(assistant_speaking, self.should_listen.is_set(), self._segmenter.in_speech)
        if not self.should_listen.is_set():
            return

        if self._hold_until is not None:
            if self._segmenter.in_speech:
                self._hold_until = None
            elif time.monotonic() >= self._hold_until:
                logger.info("Smart Turn: no more speech for %.0f ms, ending the turn", self._hold_s * 1000)
                self._segmenter.reset()
                self.model.reset_states()
                yield self._end_turn(np.concatenate(self._held))
                return

        self._heard_samples += original.size
        open_gate = self._gate.lets_through(original, cleaned, assistant_speaking)
        if DEBUG_MODE:
            self._debug.gated(open_gate, self._gate)
        scored = _to_float(cleaned) if open_gate else np.zeros(cleaned.size, dtype=np.float32)
        stretch = self._segmenter.feed(float(self.model(scored, self.sample_rate)), _to_float(original))

        if stretch is None:
            so_far = self._segmenter.samples_since_start
            if self._segmenter.in_speech and not self._announced and self._ms(so_far) >= self.min_speech_ms:
                logger.info("Speech started (%.0f ms so far)", self._ms(so_far))
                self._announce_start(so_far)
            return

        if not self.min_speech_ms <= self._ms(stretch.size) <= self.max_speech_ms:
            logger.info("Ignoring %.0f ms of speech: too short or too long", self._ms(stretch.size))
            self._announce_stop(0.0)
            if self._held:
                self._hold()
            return

        if self.turn_detector is not None:
            self._held.append(stretch)
            stretch = np.concatenate(self._held)
            if not self._is_complete(stretch):
                self._hold()
                return
        yield self._end_turn(stretch)

    # ── turns ────────────────────────────────────────────────────────

    def _is_complete(self, turn: np.ndarray) -> bool:
        seconds = turn.size / self.sample_rate
        if turn.size >= self._max_turn_samples:
            logger.info("Smart Turn: %.1f s is the longest allowed turn, ending it", seconds)
            return True
        complete, probability = self.turn_detector.is_complete(turn)
        if DEBUG_MODE or not complete:
            verdict = "complete" if complete else "incomplete, still listening"
            logger.info("Smart Turn: %s (p=%.2f, %.1f s)", verdict, probability, seconds)
        return complete

    def _hold(self) -> None:
        self._hold_until = time.monotonic() + self._hold_s

    def _end_turn(self, turn: np.ndarray) -> VADAudio:
        self._held = []
        self._hold_until = None
        if not self._announced:
            self._announce_start(turn.size)
        self.should_listen.clear()
        # scripts/parse_latency.py looks for this line.
        logger.info("Speech ended (%.0fms), stop listening", self._ms(turn.size))
        self._announce_stop(turn.size / self.sample_rate)
        return VADAudio(audio=turn)

    # ── telling the client ───────────────────────────────────────────

    def _announce_start(self, samples_ago: int) -> None:
        self._announced = True
        self._send(SpeechStartedEvent(audio_start_ms=max(0, self._now_ms() - int(self._ms(samples_ago)))))

    def _announce_stop(self, seconds: float) -> None:
        if self._announced:
            self._send(SpeechStoppedEvent(duration_s=seconds, audio_end_ms=self._now_ms()))
        self._announced = False

    def _send(self, event: SpeechStartedEvent | SpeechStoppedEvent) -> None:
        if self.text_output_queue is not None:
            self.text_output_queue.put(event)

    # ── settings and session ─────────────────────────────────────────

    def _follow_client(self, config: RuntimeConfig | None) -> None:
        """Apply the client's ``turn_detection`` when it changes."""
        audio = config.session.audio if config is not None else None
        wanted = audio.input.turn_detection if audio is not None and audio.input is not None else None
        if not wanted:
            return
        settings = wanted if isinstance(wanted, dict) else wanted.model_dump(exclude_none=True)
        if settings == self._client_settings:
            return
        self._client_settings = dict(settings)

        threshold = settings.get("threshold")
        if threshold is not None:
            self._segmenter.threshold = threshold
            logger.info("The client set the speech threshold to %s", threshold)
        silence_ms = settings.get("silence_duration_ms")
        if silence_ms is not None and self.turn_detector is None:
            self._segmenter.pause_samples = self.sample_rate * silence_ms / 1000
            logger.info("The client set the silence that ends a turn to %s ms", silence_ms)

    def on_session_end(self) -> None:
        self._segmenter.reset()
        self.model.reset_states()
        self._gate.reset()
        self._forget()
        self.should_listen.set()


def _unpack(item: VADIn) -> tuple[np.ndarray, np.ndarray, bool, RuntimeConfig | None]:
    """(original audio, cleaned audio, assistant speaking, client's settings)"""
    if isinstance(item, bytes):
        original, cleaned, assistant_speaking, config = item, item, False, None
    elif len(item) == 2:
        original, config = item
        cleaned, assistant_speaking = original, False
    else:
        original, cleaned, assistant_speaking, config = item
    return np.frombuffer(original, np.int16), np.frombuffer(cleaned, np.int16), assistant_speaking, config


def _to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768


class _DebugCounters:
    """One log line per second with DEBUG_MODE on, for tuning the noise gate.

    It counts audio that arrives while the detector isn't listening too. That shows
    whether the client keeps sending the microphone while the assistant speaks.
    """

    def __init__(self) -> None:
        self._last = 0.0
        self._clear()

    def _clear(self) -> None:
        self._arrived = self._stopped = self._during_reply = 0
        self._loudest = 0.0

    def arrived(self, assistant_speaking: bool, listening: bool, in_speech: bool) -> None:
        self._arrived += 1
        self._during_reply += assistant_speaking
        now = time.monotonic()
        if now - self._last >= 1:
            logger.info(
                "VAD heartbeat: %d chunks/s in | gated=%d far=%d maxpass=%.0f | should_listen=%s | triggered=%s",
                self._arrived,
                self._stopped,
                self._during_reply,
                self._loudest,
                listening,
                in_speech,
            )
            self._last = now
            self._clear()

    def gated(self, open_gate: bool, gate: NoiseGate) -> None:
        self._stopped += not open_gate
        if gate.last_was_loud:
            self._loudest = max(self._loudest, gate.last_loudness)
