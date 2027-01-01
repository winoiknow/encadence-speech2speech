# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Builds the parts of a conversation that talk to the outside services, as the settings say."""

from __future__ import annotations

from queue import Queue
from threading import Event
from typing import Any

from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler
from speech_to_speech.pipeline.handler_types import LLMIn, LLMOut, STTIn, STTOut, TTSIn, TTSOut
from speech_to_speech.pipeline.queue_types import (
    AudioOutItem,
    LMOutItem,
    STTOutItem,
    TextPromptItem,
    TTSInItem,
    VADOutItem,
)
from speech_to_speech.settings import Settings
from speech_to_speech.STT.remote_openai_stt_handler import RemoteOpenAISTTHandler
from speech_to_speech.TTS.elevenlabs_tts_handler import ElevenLabsTTSHandler
from speech_to_speech.TTS.minimax_tts_handler import MiniMaxTTSHandler
from speech_to_speech.TTS.remote_openai_tts_handler import RemoteOpenAITTSHandler


def tts_section(settings: Settings) -> Any:
    """The settings of the text-to-speech service in use."""
    return {
        "openai-remote": settings.openai_tts,
        "elevenlabs": settings.elevenlabs,
        "minimax": settings.minimax,
    }[settings.server.tts]


def build_stt(
    settings: Settings, stop: Event, heard: Queue[VADOutItem], text: Queue[STTOutItem], **extra: Any
) -> BaseHandler[STTIn, STTOut]:
    """``extra`` adds to the handler's setup, such as the speaker-id client."""
    return RemoteOpenAISTTHandler(stop, queue_in=heard, queue_out=text, setup_kwargs={**vars(settings.stt), **extra})


def build_llm(
    settings: Settings, stop: Event, prompts: Queue[TextPromptItem], replies: Queue[LMOutItem]
) -> BaseHandler[LLMIn, LLMOut]:
    return ResponsesApiModelHandler(stop, queue_in=prompts, queue_out=replies, setup_kwargs=vars(settings.llm))


def build_tts(
    settings: Settings, stop: Event, text: Queue[TTSInItem], sound: Queue[AudioOutItem], should_listen: Event
) -> BaseHandler[TTSIn, TTSOut]:
    handlers: dict[str, type[BaseHandler[TTSIn, TTSOut]]] = {
        "openai-remote": RemoteOpenAITTSHandler,
        "elevenlabs": ElevenLabsTTSHandler,
        "minimax": MiniMaxTTSHandler,
    }
    return handlers[settings.server.tts](
        stop,
        queue_in=text,
        queue_out=sound,
        setup_args=(should_listen,),
        setup_kwargs=vars(tts_section(settings)),
    )
