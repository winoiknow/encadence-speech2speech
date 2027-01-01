# Copyright 2024 The HuggingFace Inc. team
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.
#
# Modifications Copyright 2026 winoiknow (Eric Alborn, Anteon Group)

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess


def _require_modules(modules: list[str]) -> None:
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(f"Missing expected install-time modules: {', '.join(missing)}")


def _run_installed_cli_help() -> None:
    env = {**os.environ, "OPENAI_API_KEY": ""}
    result = subprocess.run(
        ["speech-to-speech", "--help"],
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    expected_flags = ("--mode", "--stt", "--llm_backend", "--tts")
    missing_flags = [flag for flag in expected_flags if flag not in result.stdout]
    if missing_flags:
        raise RuntimeError(f"Installed CLI --help is missing flags: {', '.join(missing_flags)}")


def _validate_package_defaults() -> None:
    from speech_to_speech.settings import read_settings

    server = read_settings([]).server
    assert (server.mode, server.stt, server.llm_backend, server.tts) == (
        "realtime",
        "openai-remote",
        "responses-api",
        "openai-remote",
    )
    assert (server.host, server.port) == ("0.0.0.0", 8765)


def _validate_default_handler_imports() -> None:
    # The remote-only handler set this build ships with.
    default_handler_modules = [
        "speech_to_speech.LLM.responses_api_language_model",
        "speech_to_speech.STT.remote_openai_stt_handler",
        "speech_to_speech.TTS.remote_openai_tts_handler",
        "speech_to_speech.TTS.elevenlabs_tts_handler",
        "speech_to_speech.TTS.minimax_tts_handler",
        "speech_to_speech.VAD.speech_detector",
    ]
    for module_name in default_handler_modules:
        importlib.import_module(module_name)


def _validate_realtime_websocket_support() -> None:
    importlib.import_module("uvicorn.protocols.websockets.websockets_impl")


def main() -> None:
    # Core runtime modules for the remote-only realtime build. No local STT/TTS/LLM
    # model packages — all inference is delegated to external services.
    required_modules = [
        "fastapi",
        "httpx",
        "numpy",
        "openai",
        "scipy",
        "transformers",
        "uvicorn",
        "websockets",
    ]

    _require_modules(required_modules)
    _run_installed_cli_help()
    _validate_package_defaults()
    _validate_default_handler_imports()
    _validate_realtime_websocket_support()
    print("speech-to-speech installed package smoke test passed")


if __name__ == "__main__":
    main()
