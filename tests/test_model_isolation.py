"""Several models at once, through the real pipeline and stand-in services.

See scripts/stress_sessions.py for how the marks work. Only voice detection is simulated.
"""

import asyncio
import json
import logging
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
import websockets

from speech_to_speech import s2s_pipeline
from speech_to_speech.management.setup import prepare
from speech_to_speech.model_catalog import load_catalog
from speech_to_speech.pipeline.session_pipeline import HandlerFactory
from speech_to_speech.utils.thread_manager import ThreadManager

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stress_sessions as stress  # noqa: E402


class LoudnessVAD:
    """Speech is whatever isn't silence."""

    def reset_states(self):
        pass

    def __call__(self, x, _rate):
        return torch.tensor(1.0 if x.abs().max() > 0.01 else 0.0)


class Rig:
    def __init__(self, tmp_path, monkeypatch, timing, limits=None, env_model=None, managed=None, more_env=None):
        self.fakes = stress.StandIns(timing)
        threading.Thread(target=self.fakes.serve_forever, daemon=True).start()
        path = tmp_path / "models.yaml"
        path.write_text(stress.models_file(self.fakes.url, limits), encoding="utf-8")
        port = stress._free_port()
        monkeypatch.setattr("sys.argv", ["s2s", "--host", "127.0.0.1", "--port", str(port), *(env_model or [])])
        monkeypatch.delenv("SERVER_API_KEY", raising=False)
        monkeypatch.setattr("speech_to_speech.pipeline.session_pipeline.S2S_MAX_SESSIONS", 32)
        args = s2s_pipeline.parse_arguments()
        s2s_pipeline.prepare_all_args(
            args.module_kwargs,
            args.responses_api_language_model_handler_kwargs,
            args.remote_openai_stt_handler_kwargs,
            args.remote_openai_tts_handler_kwargs,
            args.elevenlabs_tts_handler_kwargs,
            args.minimax_tts_handler_kwargs,
        )
        if managed is None:
            self.factory = HandlerFactory(args, load_catalog(str(path)))
        else:
            env = {
                "UNIFIED_SYSTEM_ACCESS": "True",
                "MANAGEMENT_API_KEY": managed,
                "MANAGEMENT_PORT": str(stress._free_port()),
                "S2S_SECRETS_KEY": "s" * 32,
                "S2S_DATA_DIR": str(tmp_path / "data"),
                "S2S_MODELS_FILE": str(path),
                **(more_env or {}),
            }
            self.factory = HandlerFactory(args, *prepare(env, None))
        monkeypatch.setattr(self.factory, "_new_vad_model", LoudnessVAD)
        monkeypatch.setattr(self.factory, "prewarm_vad", lambda: None)
        self.server = ThreadManager([self.factory.build_realtime_server()])
        self.server.start()
        self.url = f"ws://127.0.0.1:{port}/v1/realtime"
        deadline = time.monotonic() + 20
        while True:
            try:
                import socket

                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                assert time.monotonic() < deadline
                time.sleep(0.05)

    @property
    def service(self):
        return self.server.handlers[0].service

    def close(self):
        self.server.stop()
        self.fakes.shutdown()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rigs = []

    def make(timing=stress.Timing(0.02, 0.05, 0.02, jitter=2.0), **kwargs):
        rigs.append(Rig(tmp_path, monkeypatch, timing, **kwargs))
        return rigs[-1]

    yield make
    for r in rigs:
        r.close()


def test_callers_on_different_models_never_mix(rig, caplog):
    r = rig()
    with caplog.at_level(logging.ERROR):
        out = asyncio.run(stress.run_callers(r.url, 9, 12, interrupts=0.5))
    assert out.problems + r.fakes.problems == []
    assert [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.ERROR] == []
    # Guard against a test that proves nothing.
    assert out.turns >= 20 and out.answered >= 9 and out.interrupted >= 5 and out.reconnects > 9


def test_one_broken_model_leaves_the_others_working(rig):
    r = rig()
    r.fakes.down.add("alpha/llm")  # callers 0 and 3
    out = asyncio.run(stress.run_callers(r.url, 6, 6, interrupts=0, hangups=0))
    assert r.fakes.problems == []
    assert out.problems and all("(alpha)" in p and "silent" in p for p in out.problems)


async def _turns(r, *turns):
    """Say each turn after the previous one was answered; return the events of the last."""
    headers = {"Authorization": f"Bearer {stress.device_key('alpha')}"}
    caller = stress.Caller(0, r.url, stress.Outcome(), 1)
    async with websockets.connect(r.url, additional_headers=headers) as ws:
        await ws.recv()
        vad = {"type": "server_vad", "silence_duration_ms": 300}
        session = {"type": "realtime", "audio": {"input": {"turn_detection": vad}}}
        await ws.send(json.dumps({"type": "session.update", "session": session}))
        mic = asyncio.create_task(caller._microphone(ws))
        try:
            for ends_with in turns:
                caller.turn += 1
                caller.mic = caller._frames()
                events = []
                while not events or not (
                    ends_with(events) if callable(ends_with) else events[-1]["type"].endswith(ends_with)
                ):
                    events.append(json.loads(await asyncio.wait_for(ws.recv(), 8)))
            return events
        finally:
            mic.cancel()


@pytest.mark.parametrize("fault", ["silent", "down"])
def test_still_listening_after_speech_to_text_gave_nothing(rig, fault):
    r = rig()
    broken = getattr(r.fakes, fault)
    broken.add("alpha/stt")

    async def scenario():
        first = "response.done" if fault == "down" else "transcription.completed"
        task = asyncio.create_task(_turns(r, first, "response.done"))
        while r.fakes.requests < 4:  # three warm-ups, then the first question
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        broken.clear()
        return await task

    events = asyncio.run(scenario())
    done = [e for e in events if e["type"].endswith("transcription.completed")]
    assert [e["transcript"] for e in done] == ["caller 0 turn 2"]


def test_an_interrupted_long_reply_does_not_hold_up_the_next(rig):
    r = rig(stress.Timing(stt=0.02, llm=0.02, tts=0.3, sentences=30))

    def next_reply_starts(events):
        kinds = [e["type"] for e in events]
        understood = next((i for i, k in enumerate(kinds) if k.endswith("transcription.completed")), None)
        return understood is not None and "response.output_audio.delta" in kinds[understood:]

    start = time.monotonic()
    asyncio.run(_turns(r, "output_audio.delta", next_reply_starts))
    assert time.monotonic() - start < 6  # speaking all 30 old sentences first would take 9 s


def test_a_full_service_answers_instead_of_hanging(rig):
    r = rig(limits={"alpha-llm": 1})
    limiter = r.factory.catalog._limiters["alpha-llm"]
    limiter.wait_s = 0.2
    limiter.acquire()  # someone else has the only slot
    try:
        events = asyncio.run(_turns(r, "response.done"))
    finally:
        limiter.release()
    said = [e["transcript"] for e in events if e["type"].endswith("audio_transcript.done")]
    assert len(said) == 1 and "busy" in said[0]
