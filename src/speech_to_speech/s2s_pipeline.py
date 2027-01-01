# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Starts the server: ``speech-to-speech`` or ``python -m speech_to_speech.s2s_pipeline``."""

from __future__ import annotations

import logging
import os
import signal
import sys
from typing import Any

import nltk

from speech_to_speech.management.setup import prepare
from speech_to_speech.management.store import StoreError
from speech_to_speech.model_catalog import ModelsFileError
from speech_to_speech.pipeline.session_pipeline import HandlerFactory
from speech_to_speech.settings import SettingsError, read_settings
from speech_to_speech.utils.thread_manager import ThreadManager

logger = logging.getLogger(__name__)


def _start_logging(level: str) -> None:
    try:
        logging.basicConfig(level=level.upper(), format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    except ValueError:
        raise SettingsError("log_level must be debug, info, warning or error") from None
    # At debug level these log whole requests and messages, tool arguments included.
    for library in ("openai", "websockets"):
        logging.getLogger(library).setLevel(logging.INFO)


def _get_sentence_rules() -> None:
    """Replies are spoken sentence by sentence. The image has the rules for that; elsewhere they are downloaded."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except (LookupError, OSError):
        nltk.download("punkt_tab")


def main() -> None:
    try:
        settings = read_settings()
        _start_logging(settings.server.log_level)
        catalog, management = prepare(os.environ, settings.server.server_api_key)
    except (SettingsError, ModelsFileError, StoreError) as exc:
        sys.exit(f"Not starting: {exc}")
    _get_sentence_rules()

    server = ThreadManager([HandlerFactory(settings, catalog, management).build_realtime_server()])
    stopping = False

    def stop(*_: Any) -> None:
        nonlocal stopping
        if not stopping:  # asking twice doesn't make it faster
            stopping = True
            logger.info("Stopping")
            server.stop()
            logger.info("Stopped")

    for wanted in (signal.SIGINT, signal.SIGTERM):
        signal.signal(wanted, stop)
    server.start()
    server.wait()


if __name__ == "__main__":
    main()
