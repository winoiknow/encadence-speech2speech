# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Try a service the way a call would, and say in a line how it went."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from queue import Queue
from threading import Event
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np
import openai

from speech_to_speech.model_catalog import Model, ModelCatalog, OpenAILLM, OpenAISTT, OpenAITTS
from speech_to_speech.pipeline.messages import Transcription, TTSInput, VADAudio
from speech_to_speech.pipeline.services import build_llm, build_stt, build_tts, tts_section

if TYPE_CHECKING:
    from speech_to_speech.settings import Settings

RATE = 16000
SENTENCE = "The quick brown fox jumps over the lazy dog."
LLM_TIMEOUT_S = 30.0

Result = dict[str, Any]


@contextmanager
def _warnings() -> Iterator[list[str]]:
    """What this thread logs. The voice and speech-to-text handlers report failures only there."""
    said: list[str] = []
    thread = threading.get_ident()

    class Listener(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.thread == thread:
                said.append(record.getMessage())

    listener, log = Listener(logging.WARNING), logging.getLogger("speech_to_speech")
    log.addHandler(listener)
    try:
        yield said
    finally:
        log.removeHandler(listener)


def _timed(work: Callable[[], tuple[bool, str]], api_key: str) -> Result:
    start = time.perf_counter()
    try:
        ok, detail = work()
    except openai.APIStatusError as exc:
        ok, detail = False, f"It answered with error {exc.status_code}."
    except openai.APITimeoutError:
        ok, detail = False, "It didn't answer in time."
    except openai.APIConnectionError:
        ok, detail = False, "It can't be reached."
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    if len(api_key) >= 6:
        detail = detail.replace(api_key, "…")
    return {"ok": ok, "ms": round((time.perf_counter() - start) * 1000), "detail": detail[:300]}


def _llm(settings: Settings) -> Result:
    def work() -> tuple[bool, str]:
        handler: Any = build_llm(settings, Event(), Queue(), Queue())
        client = handler.client.with_options(max_retries=0, timeout=LLM_TIMEOUT_S)
        question = [{"type": "input_text", "text": "This is a connection test. Reply with one word: ready"}]
        answer = client.responses.create(
            model=handler.model_name, input=[{"type": "message", "role": "user", "content": question}]
        )
        text = " ".join((answer.output_text or "").split())
        return bool(text), f"Answered: {text[:100]}" if text else "It answered without any text."

    return _timed(work, settings.llm.api_key or "")


def _tts(settings: Settings) -> tuple[Result, np.ndarray]:
    sound: list[np.ndarray] = []

    def work() -> tuple[bool, str]:
        handler: Any = build_tts(settings, Event(), Queue(), Queue(), Event())
        try:
            with _warnings() as said:
                sound.extend(c for c in handler.process(TTSInput(text=SENTENCE)) if isinstance(c, np.ndarray))
        finally:
            handler.cleanup()
        seconds = sum(len(c) for c in sound) / RATE
        if said or not seconds:
            return False, said[-1] if said else "No sound came back."
        return True, f"Made {seconds:.1f} seconds of speech."

    result = _timed(work, tts_section(settings).api_key)
    return result, np.concatenate(sound) if sound else np.zeros(0, np.int16)


def _stt(settings: Settings, speech: np.ndarray | None = None) -> Result:
    audio = np.zeros(RATE, np.float32) if speech is None else speech.astype(np.float32) / 32768

    def work() -> tuple[bool, str]:
        handler: Any = build_stt(settings, Event(), Queue(), Queue())
        try:
            with _warnings() as said:
                heard = [
                    t for t in handler.process(VADAudio(audio=audio, mode="final")) if isinstance(t, Transcription)
                ]
        finally:
            handler.cleanup()
        if not heard or heard[0].failed:
            return False, said[-1] if said else "It didn't answer."
        if speech is None:
            return True, "It answered. Test a model to hear what it understands."
        return bool(heard[0].text), f"Heard: {heard[0].text}" if heard[0].text else "It heard no words in clear speech."

    return _timed(work, settings.stt.api_key)


def test_model(models: ModelCatalog, name: str, base: Settings) -> dict[str, Any]:
    """All three services: the voice says a sentence, and speech-to-text has to understand it."""
    settings = models.apply(name, base)
    tts, speech = _tts(settings)
    # Without speech there's still something to learn about speech-to-text.
    results = {"llm": _llm(settings), "stt": _stt(settings, speech if tts["ok"] else None), "tts": tts}
    return {"ok": all(r["ok"] for r in results.values()), **results}


def test_connection(connection: Any, base: Settings, voice: str) -> Result:
    """One service. The other two are placeholders that are never contacted."""
    nowhere = "http://unused.invalid"
    connections: dict[str, Any] = {
        "llm": OpenAILLM(type="openai-llm", url=nowhere, model="unused"),
        "stt": OpenAISTT(type="openai-stt", url=nowhere),
        "tts": OpenAITTS(type="openai-tts", url=nowhere),
    }
    role = {"openai-stt": "stt", "hermes": "llm", "openai-llm": "llm"}.get(connection.type, "tts")
    connections[role] = connection
    models = {"test": Model(llm="llm", stt="stt", tts="tts", voice=voice)}
    settings = ModelCatalog(connections, models, []).apply("test", base)
    return _tts(settings)[0] if role == "tts" else _llm(settings) if role == "llm" else _stt(settings)
