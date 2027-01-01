# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Start options, variables and defaults. See docs/SETTINGS_AND_PROMPTS.md."""

import inspect
import json
import os

import pytest

from speech_to_speech import s2s_pipeline, settings
from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler
from speech_to_speech.settings import RETIRED_OPTIONS, Settings, SettingsError, read_settings
from speech_to_speech.STT.remote_openai_stt_handler import RemoteOpenAISTTHandler
from speech_to_speech.TTS.elevenlabs_tts_handler import ElevenLabsTTSHandler
from speech_to_speech.TTS.minimax_tts_handler import MiniMaxTTSHandler
from speech_to_speech.TTS.remote_openai_tts_handler import RemoteOpenAITTSHandler
from speech_to_speech.VAD.speech_detector import SpeechDetector


@pytest.fixture(autouse=True)
def no_variables(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("S2S_", "STT_", "TTS_", "VAD_", "TURN_", "SPEAKER_", "MINIMAX_", "ELEVENLABS_", "SERVER_")):
            monkeypatch.delenv(name)


def _refusal(*argv: str) -> str:
    with pytest.raises(SettingsError) as refused:
        read_settings(argv)
    return str(refused.value)


def test_an_option_wins_over_a_variable_and_a_variable_over_the_default(monkeypatch):
    assert read_settings([]).server.port == 8765
    monkeypatch.setenv("S2S_PORT", "1")
    assert read_settings([]).server.port == 1
    assert read_settings(["--port", "2"]).server.port == 2


@pytest.mark.parametrize("argv", (["--log_level", "debug"], ["--log-level", "debug"], ["--log-level=debug"]))
def test_spellings(argv):
    assert read_settings(argv).server.log_level == "debug"


@pytest.mark.parametrize(
    ("argv", "expected"),
    (
        ([], True),
        (["--compact_history"], True),
        (["--compact_history", "no"], False),
        (["--compact-history", "False"], False),
        (["--no_compact_history"], False),
        (["--no-compact-history"], False),
    ),
)
def test_switches(argv, expected):
    assert read_settings(argv).llm.compact_history is expected


def test_empty_variables(monkeypatch):
    for name in ("STT_OPENAI_LANGUAGE", "TTS_OPENAI_PATH", "TTS_OPENAI_SOURCE_SAMPLE_RATE"):
        monkeypatch.setenv(name, "")
    found = read_settings([])
    assert found.stt.language == ""
    assert (found.openai_tts.path, found.openai_tts.source_sample_rate) == ("/v1/audio/speech/stream", None)


def test_retired_options_do_nothing():
    argv = [word for name in RETIRED_OPTIONS for word in (f"--{name}", "1")]
    assert read_settings([*argv, "--enable_live_transcription"]) == read_settings([])


def test_a_file_instead_of_options(tmp_path):
    path = tmp_path / "start.json"
    path.write_text(json.dumps({"port": 5, "tts": "minimax", "compact_history": False, "from_later": 1}))
    found = read_settings([str(path)])
    assert (found.server.port, found.server.tts, found.llm.compact_history) == (5, "minimax", False)
    path.write_text(json.dumps({"tts": "parrot"}))
    assert "tts must be openai-remote or elevenlabs or minimax" in _refusal(str(path))
    path.write_text("[")
    assert "can't be read" in _refusal(str(path))


def test_refusals_name_the_setting_and_never_its_value(monkeypatch):
    assert "--tts: must be openai-remote or elevenlabs or minimax" in _refusal("--tts", "s3cret")
    assert "--port: must be a whole number" in _refusal("--port", "s3cret")
    for argv in (
        ["--api_kee", "s3cret"],
        ["--api_kee=s3cret"],
        ["s3cret"],
        ["--tts_openai=s3cret"],
        ["--tts", "s3cret"],
    ):
        assert "s3cret" not in _refusal(*argv)
    monkeypatch.setenv("MINIMAX_SPEED", "s3cret")
    assert _refusal() == "MINIMAX_SPEED must be a number"


def test_a_wrong_setting_stops_the_start(monkeypatch):
    monkeypatch.setattr("sys.argv", ["s2s", "--port", "x"])
    with pytest.raises(SystemExit, match="Not starting: .*--port"):
        s2s_pipeline.main()


def test_help_shows_every_option(capsys):
    with pytest.raises(SystemExit):
        read_settings(["--help"])
    shown = capsys.readouterr().out
    assert all(f"--{name}" in shown for name in settings._options())
    assert "S2S_PORT" in shown and "audio_enhancement" not in shown


def test_sections_fit_the_handlers():
    found = Settings()
    for section, handler in (
        (found.speech, SpeechDetector),
        (found.llm, ResponsesApiModelHandler),
        (found.stt, RemoteOpenAISTTHandler),
        (found.openai_tts, RemoteOpenAITTSHandler),
        (found.elevenlabs, ElevenLabsTTSHandler),
        (found.minimax, MiniMaxTTSHandler),
    ):
        accepted = set(inspect.signature(handler.setup).parameters)
        assert set(vars(section)) - {"chat_size"} <= accepted, handler.__name__


def test_a_copy_can_be_changed_alone():
    original = Settings()
    vars(original.copy().llm)["cancel_scope"] = object()
    assert "cancel_scope" not in vars(original.llm)
