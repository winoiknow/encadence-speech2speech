# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Hands each piece of a reply to the client and to text-to-speech. See docs/SETTINGS_AND_PROMPTS.md."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from queue import Queue

from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.events import AssistantTextEvent, TokenUsageEvent
from speech_to_speech.pipeline.handler_types import LLMOut, TTSIn
from speech_to_speech.pipeline.messages import EndOfResponse, LLMResponseChunk, TokenUsage, TTSInput
from speech_to_speech.pipeline.queue_types import TextEventItem

logger = logging.getLogger(__name__)


class ReplyRouter(BaseHandler[LLMOut, TTSIn]):
    """What ``process`` yields goes to text-to-speech, what it puts in ``to_client`` to the client."""

    def setup(self, to_client: Queue[TextEventItem]) -> None:
        self.to_client = to_client

    def process(self, item: LLMOut) -> Iterator[TTSIn]:
        match item:
            case EndOfResponse():
                yield EndOfResponse()
            case TokenUsage():
                self.to_client.put(TokenUsageEvent(input_tokens=item.input_tokens, output_tokens=item.output_tokens))
            case LLMResponseChunk():
                yield from self._deliver(item)
            case _:
                logger.warning("Ignored a %s, which isn't part of a reply", type(item).__name__)

    def _deliver(self, piece: LLMResponseChunk) -> Iterator[TTSIn]:
        event = AssistantTextEvent(text=piece.text)
        if piece.tools:
            event.tools = piece.tools
            # Names only: arguments can hold keys and personal data.
            logger.info("Sending to clients: tools=%s", [tool.name for tool in piece.tools])
        self.to_client.put(event)
        if piece.text:
            logger.debug("To text-to-speech: %r", piece.text)
            yield TTSInput(
                text=piece.text,
                language_code=piece.language_code,
                runtime_config=piece.runtime_config,
                response=piece.response,
                gen=piece.gen,
            )
