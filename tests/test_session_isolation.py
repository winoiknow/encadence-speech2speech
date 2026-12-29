"""Sessions that connect at the same moment must each get their own controls."""

import threading

import pytest

import speech_to_speech.LLM.responses_api_language_model as llm_module
from speech_to_speech import s2s_pipeline
from speech_to_speech.pipeline.session_pipeline import HandlerFactory

SESSIONS = 6


@pytest.mark.parametrize("tts", ["openai-remote", "elevenlabs", "minimax"])
def test_parallel_builds_keep_their_own_controls(monkeypatch, tts):
    monkeypatch.setattr("sys.argv", ["s2s", "--tts", tts, "--responses_api_api_key", "x"])
    monkeypatch.setattr(llm_module, "_warmed", True)  # no network call
    args = s2s_pipeline.parse_arguments()
    s2s_pipeline.prepare_all_args(
        args.module_kwargs,
        args.responses_api_language_model_handler_kwargs,
        args.remote_openai_stt_handler_kwargs,
        args.remote_openai_tts_handler_kwargs,
        args.elevenlabs_tts_handler_kwargs,
        args.minimax_tts_handler_kwargs,
    )
    factory = HandlerFactory(args)

    # Hold every build after its controls are assigned, so the builds always overlap.
    barrier = threading.Barrier(SESSIONS, timeout=30)

    def wait_for_all():
        barrier.wait()

    monkeypatch.setattr(factory, "_new_vad_model", wait_for_all)
    built = [None] * SESSIONS

    def build(i):
        built[i] = factory.build_session_pipeline(f"session_{i}")

    threads = [threading.Thread(target=build, args=(i,)) for i in range(SESSIONS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(p.cancel_scope) for p in built}) == SESSIONS
    for p in built:
        vad, _stt, _notifier, lm, _lm_processor, tts_handler = p.handlers
        assert vad.text_output_queue is p.text_output
        assert lm.cancel_scope is p.cancel_scope
        assert tts_handler.cancel_scope is p.cancel_scope
    # The shared settings stay clean, so nothing leaks into the next session.
    assert "cancel_scope" not in vars(args.responses_api_language_model_handler_kwargs)
