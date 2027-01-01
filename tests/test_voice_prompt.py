# Copyright 2024 The HuggingFace Inc. team
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.
#
# Modifications Copyright 2026 winoiknow (Eric Alborn, Anteon Group)

from speech_to_speech.LLM.voice_prompt import build_voice_system_prompt


def test_voice_prompt_makes_speech_the_default():
    prompt = build_voice_system_prompt("Be concise.")

    assert "Speech is the default." in prompt
    assert "Do not use tools for ordinary conversational behavior" in prompt
    assert "acknowledgments, greetings, agreement, listening" in prompt
    assert "include one brief spoken sentence in the same response" in prompt
    assert "call at most one tool" in prompt
    assert "Prefer a spoken response without tools when uncertain." in prompt


def test_voice_prompt_preserves_idle_action_escape_hatch():
    prompt = build_voice_system_prompt("Be concise.")

    assert "idle behavior" in prompt
    assert "idle action" in prompt
