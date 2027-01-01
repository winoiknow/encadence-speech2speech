# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Checks what docs/SPEECH_DETECTION.md promises. Speech scores and the clock are simulated."""

from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from speech_to_speech.VAD import speech_detector
from speech_to_speech.VAD.noise_gate import NoiseGate
from speech_to_speech.VAD.segmenter import SpeechSegmenter
from speech_to_speech.VAD.speech_detector import SpeechDetector

PIECE = 512  # 32 ms
SPEECH, UNSURE, QUIET = 0.9, 0.5, 0.1  # around a threshold of 0.6


def piece(value):
    return np.full(PIECE, value, dtype=np.int16)


# ── segmenter ────────────────────────────────────────────────────────


def cut(scores, pause=3, lead_in=0, threshold=0.6):
    """Feed pieces numbered from 1; return the pieces in each stretch and the segmenter."""
    segmenter = SpeechSegmenter(threshold, pause * PIECE, lead_in)
    stretches = []
    for number, score in enumerate(scores, start=1):
        stretch = segmenter.feed(score, piece(number).astype(np.float32))
        if stretch is not None:
            stretches.append(stretch)
    return stretches, segmenter


def numbers(stretch):
    return [int(n) for n in dict.fromkeys(stretch)]


def test_speech_ends_after_the_pause_and_keeps_it():
    stretches, segmenter = cut([QUIET, SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET, QUIET])
    assert [numbers(s) for s in stretches] == [[2, 3, 4, 5, 6, 7]]
    assert not segmenter.in_speech


def test_a_short_pause_stays_inside_the_speech():
    stretches, _ = cut([SPEECH, QUIET, QUIET, SPEECH, QUIET, QUIET, QUIET, QUIET])
    assert [numbers(s) for s in stretches] == [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_audio_before_speech_is_added_to_the_sample():
    stretches, _ = cut([QUIET, QUIET, SPEECH, QUIET, QUIET, QUIET, QUIET], lead_in=PIECE + 10)
    assert stretches[0].size == 5 * PIECE + PIECE + 10
    assert np.count_nonzero(stretches[0] == 1) == 10


def test_unsure_scores_neither_begin_nor_end_a_pause():
    assert cut([UNSURE, SPEECH] + [UNSURE] * 20)[0] == []
    # Time still passes while unsure, but only a quiet piece ends the speech.
    stretches, _ = cut([SPEECH, QUIET] + [UNSURE] * 5 + [QUIET])
    assert [numbers(s) for s in stretches] == [list(range(1, 9))]


def test_samples_since_start_leave_out_the_audio_before():
    _, segmenter = cut([QUIET, QUIET, SPEECH, SPEECH], lead_in=2 * PIECE)
    assert segmenter.in_speech
    assert segmenter.samples_since_start == 2 * PIECE


# ── noise gate ───────────────────────────────────────────────────────


def test_gate_uses_the_original_while_the_assistant_is_silent():
    gate = NoiseGate(100, 400, 2, 4)
    assert gate.lets_through(piece(150), piece(0), False)
    assert not gate.lets_through(piece(50), piece(900), False)


def test_gate_wants_lasting_sound_while_the_assistant_speaks():
    gate = NoiseGate(100, 400, 2, 4)
    loud, soft = (piece(900), piece(500)), (piece(900), piece(50))
    assert [gate.lets_through(*p, True) for p in (loud, soft, soft, soft, loud, loud)] == [False] * 5 + [True]
    assert not gate.lets_through(*soft, True)
    gate.lets_through(piece(0), piece(0), False)  # the assistant falls silent: start over
    assert not gate.lets_through(*loud, True)


def test_gate_level_zero_is_off():
    gate = NoiseGate(0, 0, 6, 12)
    assert gate.lets_through(piece(0), piece(0), False)
    assert gate.lets_through(piece(0), piece(0), True)


# ── detector ─────────────────────────────────────────────────────────


class Rig:
    """A detector fed with scores instead of audio; 32 ms pass per piece."""

    def __init__(self, monkeypatch, verdicts=None, **settings):
        self.now = 100.0
        monkeypatch.setattr(speech_detector, "time", SimpleNamespace(monotonic=lambda: self.now))
        self.listen, self.events = Event(), Queue()
        self.listen.set()
        self.scored = []
        self.judged = []
        setup = {"min_silence_ms": 96, "min_speech_ms": 64, "speech_pad_ms": 0, **settings}
        if verdicts is not None:
            setup.update(turn_detection="smart_turn", turn_min_silence_ms=96, turn_detector=self)
            self.verdicts = iter(verdicts)
        self.detector = SpeechDetector(
            Event(),
            Queue(),
            Queue(),
            setup_args=(self.listen,),
            setup_kwargs={**setup, "vad_model": self, "text_output_queue": self.events},
        )

    available = True

    def is_complete(self, audio):
        self.judged.append(audio.size // PIECE)
        return next(self.verdicts), 0.5

    def reset_states(self):
        pass

    def __call__(self, audio, rate):
        self.scored.append(audio)
        return self.score

    def feed(self, *scores, item=None):
        turns = []
        for self.score in scores:
            self.now += 0.032
            turns += [turn.audio for turn in self.detector.process(item or piece(1000).tobytes())]
        return turns

    def told(self):
        out = []
        while not self.events.empty():
            event = self.events.get()
            out.append((event.type, event.audio_start_ms if event.type == "speech_started" else event.audio_end_ms))
        return out


def client_wants(**settings):
    return SimpleNamespace(
        session=SimpleNamespace(audio=SimpleNamespace(input=SimpleNamespace(turn_detection=settings)))
    )


def test_a_turn_is_announced_passed_on_and_stops_listening(monkeypatch):
    rig = Rig(monkeypatch)
    assert rig.feed(QUIET, SPEECH) == []
    assert rig.told() == []  # not long enough yet
    rig.feed(SPEECH)
    assert rig.told() == [("speech_started", 32)]
    (turn,) = rig.feed(QUIET, QUIET, QUIET, QUIET)
    assert turn.dtype == np.float32
    assert turn.size == 6 * PIECE
    assert rig.told() == [("speech_stopped", 224)]
    assert not rig.listen.is_set()
    assert rig.feed(SPEECH, SPEECH, SPEECH) == [] and rig.told() == []
    rig.listen.set()
    assert len(rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)) == 1


def test_short_speech_is_announced_together_with_its_end(monkeypatch):
    rig = Rig(monkeypatch, min_speech_ms=200, speech_pad_ms=96)
    assert len(rig.feed(QUIET, QUIET, QUIET, SPEECH, QUIET, QUIET, QUIET, QUIET)) == 1
    assert rig.told() == [("speech_started", 0), ("speech_stopped", 256)]


@pytest.mark.parametrize(
    "limits, told", [({"min_speech_ms": 1000}, []), ({"max_speech_ms": 100}, ["speech_started", "speech_stopped"])]
)
def test_too_short_or_too_long_is_ignored(monkeypatch, limits, told):
    rig = Rig(monkeypatch, **limits)
    assert rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET) == []
    assert [name for name, _ in rig.told()] == told
    assert rig.listen.is_set()


def test_the_cleaned_audio_decides_and_the_original_is_kept(monkeypatch):
    rig = Rig(monkeypatch)
    item = (piece(1000).tobytes(), piece(200).tobytes(), False, None)
    (turn,) = rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET, item=item)
    assert set(rig.scored[0] * 32768) == {200}
    assert set(turn * 32768) == {1000}


def test_audio_below_the_gate_is_scored_as_silence_but_kept(monkeypatch):
    rig = Rig(monkeypatch, input_rms_gate=2000)
    (turn,) = rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)
    assert not np.any(rig.scored)
    assert set(turn * 32768) == {1000}


def test_the_client_can_change_threshold_and_silence(monkeypatch):
    rig = Rig(monkeypatch)
    config = client_wants(type="server_vad", threshold=0.3, silence_duration_ms=32)
    item = (piece(1000).tobytes(), config)
    assert len(rig.feed(0.4, 0.4, QUIET, QUIET, item=item)) == 1


def test_smart_turn_joins_speech_until_it_is_complete(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[False, True])
    said = [SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET]
    assert rig.feed(*said) == []
    assert rig.listen.is_set()
    (turn,) = rig.feed(*said)
    assert rig.judged == [6, 12]
    assert turn.size == 12 * PIECE
    assert rig.told() == [("speech_started", 0), ("speech_stopped", 384)]


def test_a_held_turn_ends_when_nothing_follows(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[False], turn_hold_grace_ms=320)
    rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)
    assert rig.feed(*[QUIET] * 9) == []
    (turn,) = rig.feed(QUIET, QUIET)
    assert turn.size == 6 * PIECE


def test_a_held_turn_ends_when_only_a_rejected_sound_follows(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[False], turn_hold_grace_ms=320, min_speech_ms=180)
    rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)
    rig.feed(SPEECH, QUIET, QUIET, QUIET, QUIET)  # 160 ms
    (turn,) = rig.feed(*[QUIET] * 11)
    assert turn.size == 6 * PIECE


def test_the_longest_turn_ends_without_asking(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[], turn_max_s=0.19)
    assert len(rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)) == 1


def test_smart_turn_keeps_its_own_pause(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[True])
    item = (piece(1000).tobytes(), client_wants(silence_duration_ms=2000))
    assert len(rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET, item=item)) == 1


def test_without_its_model_smart_turn_is_left_out(monkeypatch):
    rig = Rig(monkeypatch, turn_detection="smart_turn", smart_turn_model_path="missing.onnx")
    assert rig.detector.turn_detector is None
    assert len(rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)) == 1


def test_a_new_session_starts_clean(monkeypatch):
    rig = Rig(monkeypatch, verdicts=[False, True])
    rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET, SPEECH)
    rig.told()
    rig.listen.clear()
    rig.detector.on_session_end()
    assert rig.listen.is_set()
    (turn,) = rig.feed(SPEECH, SPEECH, QUIET, QUIET, QUIET, QUIET)
    assert turn.size == 6 * PIECE
    assert rig.told() == [("speech_started", 0), ("speech_stopped", 192)]
