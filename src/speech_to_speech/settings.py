# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""All settings of the server, and how they are read. See docs/SETTINGS_AND_PROMPTS.md."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, NoReturn

# Needed by older versions. Accepted so that start commands keep working, but they do nothing.
RETIRED_OPTIONS = (
    "audio_enhancement",
    "enable_live_transcription",
    "no_enable_live_transcription",
    "enable_realtime_transcription",
    "init_chat_prompt",
    "init_chat_role",
    "live_transcription_min_silence_ms",
    "live_transcription_update_interval",
    "realtime_processing_pause",
    "user_role",
)


class SettingsError(ValueError):
    """A setting that can't be used. The message says which one."""


def _on_off(text: str) -> bool:
    word = text.strip().lower()
    if word in ("true", "yes", "t", "y", "1"):
        return True
    if word in ("false", "no", "f", "n", "0"):
        return False
    raise ValueError(text)


_NEEDS: dict[Callable[[str], Any], str] = {int: "a whole number", float: "a number", _on_off: "true or false"}


def _setting(
    default: Any,
    about: str = "",
    *,
    option: str | None = None,
    env: str | None = None,
    kind: Callable[[str], Any] = str,
    choices: tuple[str, ...] = (),
    empty_is_default: bool = False,
) -> Any:
    """One field of a section. Without ``option`` it can only be set by its variable."""

    def initial() -> Any:
        text = os.environ.get(env) if env else None
        if text is None or (empty_is_default and not text):
            return default
        try:
            return kind(text)
        except ValueError:
            raise SettingsError(f"{env} must be {_NEEDS[kind]}") from None

    source = f" Variable: {env}." if env else ""
    shown = "" if default in (None, "") else f" Default: {default}."
    about = f"{about}{source}{shown}".replace("%", "%%")
    return field(
        default_factory=initial,
        metadata={"option": option, "about": about, "kind": kind, "choices": choices, "default": default},
    )


@dataclass
class ServerSettings:
    mode: str = _setting("realtime", "How the server runs.", option="mode", choices=("realtime",))
    host: str = _setting("0.0.0.0", "Address to listen on.", option="host", env="S2S_HOST")
    port: int = _setting(8765, "Port to listen on.", option="port", env="S2S_PORT", kind=int)
    stt: str = _setting("openai-remote", "Speech-to-text service.", option="stt", choices=("openai-remote",))
    llm_backend: str = _setting(
        "responses-api", "Language model service.", option="llm_backend", choices=("responses-api",)
    )
    tts: str = _setting(
        "openai-remote",
        "Text-to-speech service; openai-remote is any server with OpenAI's interface.",
        option="tts",
        choices=("openai-remote", "elevenlabs", "minimax"),
    )
    log_level: str = _setting("info", "How much to log: debug, info, warning or error.", option="log_level")
    server_api_key: str | None = _setting(
        None,
        "Key that clients must send as 'Authorization: Bearer <key>'. Without one, anyone can connect.",
        option="server_api_key",
        env="SERVER_API_KEY",
    )


@dataclass
class SpeechSettings:
    """When someone is talking, and when they have finished. See docs/SPEECH_DETECTION.md."""

    thresh: float = _setting(0.6, "Score from 0 to 1 at which a sound counts as speech.", option="thresh", kind=float)
    sample_rate: int = _setting(16000, "Samples per second of the incoming audio.", option="sample_rate", kind=int)
    min_silence_ms: int = _setting(300, "Silence that ends speech, in ms.", option="min_silence_ms", kind=int)
    min_speech_ms: int = _setting(500, "Ignore speech shorter than this, in ms.", option="min_speech_ms", kind=int)
    max_speech_ms: float = _setting(
        float("inf"), "Ignore speech longer than this, in ms.", option="max_speech_ms", kind=float
    )
    speech_pad_ms: int = _setting(500, "Audio kept from before speech began, in ms.", option="speech_pad_ms", kind=int)
    input_rms_gate: float = _setting(
        100.0,
        "Loudness a sound must reach to be heard while the assistant is silent. 0 turns this off. To tune it, see "
        "'maxpass' in the log with DEBUG_MODE=on: set it above the echo and below your voice.",
        option="input_rms_gate",
        env="VAD_INPUT_RMS_GATE",
        kind=float,
    )
    input_rms_gate_far: float = _setting(
        400.0,
        "The same while the assistant speaks, measured after echo cancellation. 0 turns this off.",
        option="input_rms_gate_far",
        env="VAD_INPUT_RMS_GATE_FAR",
        kind=float,
    )
    far_sustain_min: int = _setting(
        6,
        "While the assistant speaks, this many of the last far_sustain_window pieces must be loud enough. Higher "
        "means fewer false interruptions, but short ones can be missed.",
        option="far_sustain_min",
        env="VAD_FAR_SUSTAIN_MIN",
        kind=int,
    )
    far_sustain_window: int = _setting(
        12,
        "Number of 32 ms pieces that far_sustain_min looks at.",
        option="far_sustain_window",
        env="VAD_FAR_SUSTAIN_WINDOW",
        kind=int,
    )
    turn_detection: str = _setting(
        "vad",
        "What ends a turn: 'vad' (silence) or 'smart_turn' (a model that hears whether you have finished).",
        option="turn_detection",
        env="TURN_DETECTION",
    )
    turn_min_silence_ms: int = _setting(
        300,
        "Smart Turn: silence before the model is asked, in ms.",
        option="turn_min_silence_ms",
        env="TURN_MIN_SILENCE_MS",
        kind=int,
    )
    turn_max_s: float = _setting(
        30.0,
        "Smart Turn: longest turn, in seconds.",
        option="turn_max_s",
        env="TURN_MAX_S",
        kind=float,
    )
    turn_threshold: float = _setting(
        0.5,
        "Smart Turn: how sure the model must be, from 0 to 1. Higher waits longer and cuts you off less.",
        option="turn_threshold",
        env="SMART_TURN_THRESHOLD",
        kind=float,
    )
    turn_hold_grace_ms: int = _setting(
        3000,
        "Smart Turn: silence after which the turn ends even if the model expects more, in ms. Keep it longer than "
        "a pause to think.",
        option="turn_hold_grace_ms",
        env="TURN_HOLD_GRACE_MS",
        kind=int,
    )
    smart_turn_model_path: str = _setting(
        "/app/models/smart-turn-v3.2-cpu.onnx",
        "Smart Turn: the model file.",
        option="smart_turn_model_path",
        env="SMART_TURN_MODEL_PATH",
    )


@dataclass
class LLMSettings:
    model_name: str = _setting("gpt-5.4-mini", "Language model to ask for.", option="model_name")
    api_key: str | None = _setting(None, "Key of the language model service.", option="responses_api_api_key")
    base_url: str | None = _setting(
        None, "Address of the language model service. Without one, OpenAI.", option="responses_api_base_url"
    )
    stream: bool = _setting(
        True, "Receive the reply while it is being written.", option="responses_api_stream", kind=_on_off
    )
    request_timeout_s: float = _setting(
        60.0,
        "Longest wait for the next piece of a reply, in seconds. An agent can be silent for a while as it uses tools.",
        option="responses_api_request_timeout_s",
        env="LLM_REQUEST_TIMEOUT_S",
        kind=float,
    )
    disable_thinking: bool = _setting(
        True,
        "Ask the service not to reason before it answers. Not sent to OpenAI itself.",
        option="responses_api_disable_thinking",
        kind=_on_off,
    )
    stream_batch_sentences: int = _setting(
        3,
        "Sentences collected before they are spoken. 1 starts speaking soonest.",
        option="stream_batch_sentences",
        env="STREAM_BATCH_SENTENCES",
        kind=int,
    )
    chat_size: int = _setting(30, "Turns of the conversation to remember.", option="chat_size", kind=int)
    compact_history: bool = _setting(
        True,
        "Summarize older turns instead of forgetting them. Costs an extra request each time.",
        option="compact_history",
        kind=_on_off,
    )
    enable_lang_prompt: bool = _setting(
        False, "Ask for a reply in the language that was spoken.", option="enable_lang_prompt", kind=_on_off
    )


@dataclass
class STTSettings:
    base_url: str = _setting(
        "http://localhost:8000", "Address of the service.", option="stt_openai_base_url", env="STT_OPENAI_BASE_URL"
    )
    api_key: str = _setting("sk-unused", "Key of the service.", option="stt_openai_api_key", env="STT_OPENAI_API_KEY")
    model: str = _setting(
        "Systran/faster-whisper-large-v3", "Model to ask for.", option="stt_openai_model", env="STT_OPENAI_MODEL"
    )
    language: str | None = _setting(
        "en", "Language that is spoken, such as en or de.", option="stt_openai_language", env="STT_OPENAI_LANGUAGE"
    )
    timeout: float = _setting(30.0, "Longest wait, in seconds.", option="stt_openai_timeout", kind=float)


@dataclass
class OpenAITTSSettings:
    base_url: str = _setting(
        "http://localhost:8880", "Address of the service.", option="tts_openai_base_url", env="TTS_OPENAI_BASE_URL"
    )
    api_key: str = _setting("sk-unused", "Key of the service.", option="tts_openai_api_key", env="TTS_OPENAI_API_KEY")
    voice: str = _setting("default", "Voice to speak with.", option="tts_openai_voice", env="TTS_OPENAI_VOICE")
    model: str = _setting("tts-1", "Model to ask for.", option="tts_openai_model", env="TTS_OPENAI_MODEL")
    timeout: float = _setting(60.0, "Longest wait, in seconds.", option="tts_openai_timeout", kind=float)
    speed: float = _setting(
        1.0, "How fast to speak; 1 is normal.", option="tts_openai_speed", env="TTS_OPENAI_SPEED", kind=float
    )
    path: str = _setting(
        "/v1/audio/speech/stream",
        "Path on the service. Use /v1/audio/speech if it only has OpenAI's own one.",
        option="tts_openai_path",
        env="TTS_OPENAI_PATH",
        empty_is_default=True,
    )
    source_sample_rate: int | None = _setting(
        None,
        "Samples per second of the service's audio, if it doesn't say so itself. Without this, 24000 on "
        "/v1/audio/speech and 16000 elsewhere.",
        option="tts_openai_source_sample_rate",
        env="TTS_OPENAI_SOURCE_SAMPLE_RATE",
        kind=int,
        empty_is_default=True,
    )


@dataclass
class ElevenLabsSettings:
    api_key: str = _setting("", "ElevenLabs key.", option="tts_elevenlabs_api_key", env="ELEVENLABS_API_KEY")
    voice_id: str = _setting("", "Voice to speak with.", option="tts_elevenlabs_voice_id", env="ELEVENLABS_VOICE_ID")
    model_id: str = _setting(
        "eleven_flash_v2_5", "Model to ask for.", option="tts_elevenlabs_model_id", env="ELEVENLABS_MODEL_ID"
    )
    output_format: str = _setting(
        "pcm_16000",
        "Audio format: pcm_<rate> (needs a paid plan) or ulaw_8000. mp3 doesn't work.",
        option="tts_elevenlabs_output_format",
        env="ELEVENLABS_OUTPUT_FORMAT",
    )
    base_url: str = _setting(
        "https://api.elevenlabs.io",
        "Address of the service.",
        option="tts_elevenlabs_base_url",
        env="ELEVENLABS_BASE_URL",
    )
    timeout: float = _setting(
        60.0, "Longest wait, in seconds.", option="tts_elevenlabs_timeout", env="ELEVENLABS_TIMEOUT", kind=float
    )
    stability: float = _setting(
        0.5,
        "How even the voice is, from 0 to 1.",
        option="tts_elevenlabs_stability",
        env="ELEVENLABS_STABILITY",
        kind=float,
    )
    similarity_boost: float = _setting(
        0.75,
        "How close it stays to the original voice, from 0 to 1.",
        option="tts_elevenlabs_similarity_boost",
        env="ELEVENLABS_SIMILARITY_BOOST",
        kind=float,
    )


@dataclass
class MiniMaxSettings:
    api_key: str = _setting("", "MiniMax key.", option="tts_minimax_api_key", env="MINIMAX_API_KEY")
    voice_id: str = _setting(
        "",
        "Voice to speak with: a cloned one or one of MiniMax's own.",
        option="tts_minimax_voice_id",
        env="MINIMAX_VOICE_ID",
    )
    model: str = _setting("speech-02-turbo", "Model to ask for.", option="tts_minimax_model", env="MINIMAX_MODEL")
    ws_url: str = _setting(
        "wss://api.minimax.io/ws/v1/t2a_v2",
        "Address of the service. In mainland China the host is api.minimaxi.com.",
        option="tts_minimax_ws_url",
        env="MINIMAX_WS_URL",
    )
    group_id: str = _setting(
        "", "Group ID, if your account needs one.", option="tts_minimax_group_id", env="MINIMAX_GROUP_ID"
    )
    speed: float = _setting(
        1.0, "How fast to speak; 1 is normal.", option="tts_minimax_speed", env="MINIMAX_SPEED", kind=float
    )
    timeout: float = _setting(
        20.0, "Longest wait, in seconds.", option="tts_minimax_timeout", env="MINIMAX_TIMEOUT", kind=float
    )


def _env_switch(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class SpeakerIdSettings:
    """Recognizing who speaks. Only variables, no start options; off unless switched on."""

    enabled: bool = _setting(False, env="SPEAKER_ID_ENABLED", kind=_env_switch)
    base_url: str = _setting("http://speaker-id:9100", env="SPEAKER_ID_BASE_URL")
    api_key: str = _setting("", env="SPEAKER_ID_API_KEY")
    timeout: float = _setting(1.5, env="SPEAKER_ID_TIMEOUT", kind=float)
    # Put before what a known person says. {name} and {speaker_id} are filled in; empty adds nothing.
    label_format: str = _setting("[{name}] ", env="SPEAKER_ID_LABEL_FORMAT")
    # Separating several voices runs beside the conversation, so it may take longer.
    diarize_enabled: bool = _setting(False, env="SPEAKER_DIARIZE_ENABLED", kind=_env_switch)
    diarize_timeout: float = _setting(5.0, env="SPEAKER_DIARIZE_TIMEOUT", kind=float)


@dataclass
class Settings:
    """One section per part of the server; ``vars(section)`` is what its handler is set up with."""

    server: ServerSettings = field(default_factory=ServerSettings)
    speech: SpeechSettings = field(default_factory=SpeechSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    stt: STTSettings = field(default_factory=STTSettings)
    openai_tts: OpenAITTSSettings = field(default_factory=OpenAITTSSettings)
    elevenlabs: ElevenLabsSettings = field(default_factory=ElevenLabsSettings)
    minimax: MiniMaxSettings = field(default_factory=MiniMaxSettings)
    speaker: SpeakerIdSettings = field(default_factory=SpeakerIdSettings)

    def copy(self) -> Settings:
        """Its own sections over the same values, so that a conversation can add to them."""
        return Settings(**{f.name: copy.copy(getattr(self, f.name)) for f in fields(self)})


_SECTIONS: dict[str, tuple[str, type]] = {
    "server": ("Server", ServerSettings),
    "speech": ("Speech detection", SpeechSettings),
    "llm": ("Language model", LLMSettings),
    "stt": ("Speech-to-text", STTSettings),
    "openai_tts": ("Text-to-speech: openai-remote", OpenAITTSSettings),
    "elevenlabs": ("Text-to-speech: elevenlabs", ElevenLabsSettings),
    "minimax": ("Text-to-speech: minimax", MiniMaxSettings),
}


def _options() -> dict[str, tuple[str, Any]]:
    """Option name → its section and field."""
    return {
        f.metadata["option"]: (section, f)
        for section, (_, cls) in _SECTIONS.items()
        for f in fields(cls)
        if f.metadata["option"]
    }


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        message = message.split("=")[0] if message.startswith("ambiguous") else message  # leave the value out
        raise SettingsError(f"{message}. See --help for all options")


def _reader(kind: Callable[[str], Any], choices: tuple[str, ...]) -> Callable[[str], Any]:
    def read(text: str) -> Any:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be {_NEEDS[kind]}") from None
        if choices and value not in choices:
            raise argparse.ArgumentTypeError(f"must be {' or '.join(choices)}")
        return value

    return read


def _spellings(name: str) -> list[str]:
    return list(dict.fromkeys((f"--{name}", f"--{name.replace('_', '-')}")))


def _from_command_line(argv: Sequence[str]) -> dict[str, Any]:
    parser = _Parser(
        prog="speech-to-speech",
        description="Real-time voice server. Options win over variables, and variables over defaults.",
        argument_default=argparse.SUPPRESS,
    )
    for section, (title, cls) in _SECTIONS.items():
        group = parser.add_argument_group(title)
        for f in fields(cls):
            name, kind = f.metadata["option"], f.metadata["kind"]
            extra: dict[str, Any] = {"nargs": "?", "const": True} if kind is _on_off else {}
            group.add_argument(
                *_spellings(name),
                dest=name,
                type=_reader(kind, f.metadata["choices"]),
                metavar="|".join(f.metadata["choices"]) or {int: "NUMBER", float: "NUMBER"}.get(kind, "VALUE"),
                help=f.metadata["about"],
                **extra,
            )
            if kind is _on_off:
                group.add_argument(*_spellings(f"no_{name}"), dest=name, action="store_false", help=argparse.SUPPRESS)
    for name in RETIRED_OPTIONS:
        parser.add_argument(*_spellings(name), dest="_retired", nargs="?", help=argparse.SUPPRESS)
    given, unknown = parser.parse_known_args(argv)
    if unknown:
        # Only names: a value can be a key whose option was misspelled.
        names = [word.split("=")[0] for word in unknown if word.startswith("--")]
        parser.error(f"unknown option {', '.join(names)}" if names else "a value without an option")
    return {name: value for name, value in vars(given).items() if name != "_retired"}


def _from_file(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as file:
            content = json.load(file)
    except (OSError, ValueError) as exc:
        raise SettingsError(f"{path} can't be read: {type(exc).__name__}") from None
    if not isinstance(content, dict):
        raise SettingsError(f"{path} must hold one JSON object")
    given = {}
    for name, (_, f) in _options().items():
        if name not in content:
            continue
        value = content[name]
        if value is not None:
            try:
                value = _reader(f.metadata["kind"], f.metadata["choices"])(str(value))
            except argparse.ArgumentTypeError as exc:
                raise SettingsError(f"{path}: {name} {exc}") from None
        elif f.metadata["default"] is not None:
            raise SettingsError(f"{path}: {name} can't be empty")
        given[name] = value
    return given


def read_settings(argv: Sequence[str] | None = None) -> Settings:
    """The settings from the command line (or its .json file), the environment and the defaults."""
    argv = sys.argv[1:] if argv is None else argv
    from_file = len(argv) == 1 and argv[0].endswith(".json")
    given = _from_file(argv[0]) if from_file else _from_command_line(argv)
    values: dict[str, dict[str, Any]] = {section: {} for section in _SECTIONS}
    for name, (section, f) in _options().items():
        if name in given:
            values[section][f.name] = given[name]
    return Settings(**{section: cls(**values[section]) for section, (_, cls) in _SECTIONS.items()})
