"""What people say, and the replies, reach the log only with LOG_SPEECH=on."""

import logging
from queue import Queue
from threading import Event

import httpx
import numpy as np
import pytest
from openai.types.responses import ResponseFunctionToolCall

from speech_to_speech import debug
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.messages import LLMResponseChunk, Transcription, TTSInput, VADAudio
from speech_to_speech.STT.remote_openai_stt_handler import RemoteOpenAISTTHandler
from speech_to_speech.STT.transcription_notifier import TranscriptionNotifier
from speech_to_speech.TTS.elevenlabs_tts_handler import ElevenLabsTTSHandler
from speech_to_speech.TTS.minimax_tts_handler import MiniMaxTTSHandler
from speech_to_speech.TTS.remote_openai_tts_handler import RemoteOpenAITTSHandler

WORDS = "the alarm code is [red] 4711"


def _run_turn():
    """Pass WORDS through every step that handles text."""

    def refuse(request):
        return httpx.Response(503)

    stt = object.__new__(RemoteOpenAISTTHandler)
    stt.stop_event = Event()
    stt.setup()
    stt._client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"text": WORDS})))
    heard = list(stt.process(VADAudio(audio=np.zeros(1600, dtype=np.float32), mode="final")))
    assert heard[0].text == WORDS

    notifier = object.__new__(TranscriptionNotifier)
    notifier.setup(text_output_queue=Queue())
    list(notifier.process(Transcription(text=WORDS, language_code="en")))

    processor = object.__new__(LMOutputProcessor)
    processor.setup(text_output_queue=Queue())
    tool = ResponseFunctionToolCall(type="function_call", name="lookup", call_id="c1", arguments="{}")
    list(processor.process(LLMResponseChunk(text=WORDS, tools=[tool])))

    for handler_class in (RemoteOpenAITTSHandler, ElevenLabsTTSHandler, MiniMaxTTSHandler):
        tts = object.__new__(handler_class)
        tts.stop_event = Event()
        kwargs = {"ws_url": "ws://127.0.0.1:9"} if handler_class is MiniMaxTTSHandler else {}
        tts.setup(Event(), **kwargs)
        if hasattr(tts, "_client"):
            tts._client = httpx.Client(transport=httpx.MockTransport(refuse))
        list(tts.process(TTSInput(text=WORDS)))


@pytest.mark.parametrize("enabled", [False, True])
def test_speech_is_logged_only_when_enabled(monkeypatch, caplog, capsys, enabled):
    monkeypatch.setattr(debug, "LOG_SPEECH", enabled)
    with caplog.at_level(logging.INFO):
        _run_turn()
    printed = capsys.readouterr().out
    if enabled:
        assert printed.count(f"USER: {WORDS}") == 1
        assert printed.count(f"ASSISTANT: {WORDS}") == 3
        assert WORDS in caplog.text
    else:
        assert "4711" not in printed + caplog.text
        assert "Transcription completed" in caplog.text
