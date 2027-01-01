# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Voice instructions, summaries, spoken text and delivery. See docs/SETTINGS_AND_PROMPTS.md."""

from queue import Queue

import pytest

from speech_to_speech.LLM.history_summary import build_summarizer
from speech_to_speech.LLM.reply_router import ReplyRouter
from speech_to_speech.LLM.spoken_text import for_speech, spoken_language
from speech_to_speech.LLM.voice_prompt import build_voice_system_prompt
from speech_to_speech.pipeline.events import AssistantTextEvent, TokenUsageEvent
from speech_to_speech.pipeline.messages import EndOfResponse, LLMResponseChunk, TokenUsage, TTSInput


def test_the_clients_instructions_stand_before_the_speaking_rules():
    prompt = build_voice_system_prompt("  You are {name}, a pirate.\n")
    before, own, after = prompt.split("\n---\n")
    assert own == "You are {name}, a pirate."
    assert "follow them" in before
    for rule in (
        "usually one sentence",
        "no markdown",
        "as many tools as the request needs and no more",
        "an idle action",
        "When in doubt, speak",
    ):
        assert rule in after


@pytest.mark.parametrize(
    ("text", "spoken"),
    (
        ("I’ll say “hi” …", 'I\'ll say "hi" …'),
        ("Hello 👋 there 👩‍🚀 1️⃣", "Hello  there  1"),
        ("50% & $5 or 5 €", "50% & $5 or 5 €"),
        ("line\nnext\ttab", "line\nnext\ttab"),
        ("你好。吃了吗？", "你好。吃了吗？"),
        ("नमस्ते दुनिया।", "नमस्ते दुनिया।"),
        ("• item → done ✓", " item  done "),
    ),
)
def test_only_what_can_be_spoken_stays(text, spoken):
    assert for_speech(text) == spoken


def test_languages():
    assert spoken_language("fr-auto") == ("fr", "French")
    assert spoken_language("xx-auto") == ("xx", None)
    assert spoken_language(None) == (None, None)


CONVERSATION = [
    {"type": "message", "role": "system", "content": "Be nice."},
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Is it raining?"}]},
    {"type": "function_call", "name": "weather", "arguments": "{}"},
    {"type": "function_call_output", "output": "dry"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "No."}]},
]


@pytest.mark.parametrize("wrap", ("%s", "```json\n%s\n```", "Sure {here}: %s Anything else?"))
def test_a_summary(wrap):
    asked = []

    def ask(instructions, message):
        asked.append(message)
        return wrap % '{"user_summary": " Asked about {rain}. ", "assistant_summary": "Said no."}'

    result = build_summarizer(ask)(CONVERSATION)
    assert (result.user_summary, result.assistant_summary) == ("Asked about {rain}.", "Said no.")
    order = [asked[0].index(part) for part in ("User: Is it raining?", "weather", "dry", "Assistant: No.")]
    assert order == sorted(order)
    assert "Be nice" not in asked[0]


@pytest.mark.parametrize(
    "answer", ("private words", '{"user_summary": "private words"}', '{"user_summary": "x", "assistant_summary": null}')
)
def test_a_failed_summary_doesnt_quote_the_conversation(answer):
    with pytest.raises(ValueError) as failed:
        build_summarizer(lambda *_: answer)(CONVERSATION)
    assert "private" not in str(failed.value)


def test_nothing_to_summarize_asks_nobody():
    assert build_summarizer(lambda *_: pytest.fail("asked"))(CONVERSATION[:1]).user_summary == ""


def test_delivery():
    router = object.__new__(ReplyRouter)
    client: Queue = Queue()
    router.setup(to_client=client)

    spoken = list(router.process(LLMResponseChunk(text="Hi.", language_code="en", gen=3)))
    assert [(type(s), s.text, s.language_code, s.gen) for s in spoken] == [(TTSInput, "Hi.", "en", 3)]
    assert list(router.process(LLMResponseChunk(text=""))) == []  # only a tool call
    assert list(router.process(TokenUsage(input_tokens=5, output_tokens=7))) == []
    assert [type(e) for e in router.process(EndOfResponse())] == [EndOfResponse]
    sent = [client.get_nowait() for _ in range(client.qsize())]
    assert [type(e) for e in sent] == [AssistantTextEvent, AssistantTextEvent, TokenUsageEvent]
    assert (sent[2].input_tokens, sent[2].output_tokens) == (5, 7)
