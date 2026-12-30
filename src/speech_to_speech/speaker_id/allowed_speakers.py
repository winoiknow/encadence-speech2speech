# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Keep the names of people a model may not know about out of its conversations."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from speech_to_speech.pipeline.messages import SpeakerCorrection, SpeakerLabel


class AllowedSpeakers:
    """The shared speaker-id client, reporting everyone not on the list as unknown.

    The name, the ID and the scores are all left out, so nothing hints at who it was.
    """

    def __init__(self, client: Any, names: Iterable[str]) -> None:
        self._client = client
        self._names = {n.strip().casefold() for n in names}

    def _allowed(self, speaker: Any) -> bool:
        return any(v and v.strip().casefold() in self._names for v in (speaker.name, speaker.speaker_id))

    def identify(self, wav_bytes: bytes) -> SpeakerLabel:
        label: SpeakerLabel = self._client.identify(wav_bytes)
        return label if self._allowed(label) else SpeakerLabel(decision="unknown")

    def diarize(self, wav_bytes: bytes, item_id: str, revision: int = 1) -> SpeakerCorrection:
        result: SpeakerCorrection = self._client.diarize(wav_bytes, item_id=item_id, revision=revision)
        hidden: dict[str, str] = {}  # keep two hidden people apart without naming them
        segments = []
        for span in result.segments:
            if span.decision == "known" and not self._allowed(span):
                who = span.speaker_id or span.name or span.label
                label = hidden.setdefault(who, f"unknown {len(hidden) + 1}")
                span = type(span)(start=span.start, end=span.end, decision="unknown", label=label)
            segments.append(span)
        return result.model_copy(update={"segments": segments})
