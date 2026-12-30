# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Prove that callers never get each other's words, sound, history or services.

Stand-in STT, LLM and TTS services leave a mark on everything they return, and many
callers talk, interrupt and hang up at random. A caller's audio carries two tones: who is
calling and which turn it is. A reply carries three: caller, turn and model. Anything that
reaches the wrong place is reported.

This starts its own stand-ins and its own s2s server; no real service is contacted:

    python scripts/stress_sessions.py --wav speech.wav --levels 1,2,4,8,16

The WAV must hold about a second of speech, so the real voice detection runs too. The
same parts run in tests/test_model_isolation.py with a simulated voice detector.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import multiprocessing
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import websockets

RATE = 16000  # caller → s2s
REPLY_RATE = 24000  # TTS stand-in → s2s → caller
FRAME = RATE // 50  # 20 ms
TURNS = 50  # turn numbers repeat after this many
MODELS = ("alpha", "beta", "gamma")
SAID = re.compile(r"caller (\d+) turn (\d+)", re.I)

# ── Marks ────────────────────────────────────────────────────────────


def _tones(freqs: list[int], seconds: float, rate: int, level: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return sum(level * np.sin(2 * np.pi * f * t) for f in freqs)  # type: ignore[return-value]


def _strongest(samples: np.ndarray, rate: int, first: int, step: int, count: int) -> int:
    """Which of ``count`` tones, starting at ``first`` Hz, is loudest."""
    windowed = samples * np.hanning(len(samples))
    t = np.arange(len(samples)) / rate
    power = [abs(np.dot(windowed, np.exp(-2j * np.pi * (first + step * i) * t))) for i in range(count)]
    return int(np.argmax(power))


def mark_question(caller: int, turn: int, speech: np.ndarray | None = None) -> bytes:
    seconds = 0.8 if speech is None else len(speech) / RATE
    marks = _tones([5000 + 40 * caller, 6500 + 25 * (turn % TURNS)], seconds, RATE, 1500)
    if speech is not None:
        marks = marks[: len(speech)] + speech * 0.7
    return marks.clip(-32768, 32767).astype("<i2").tobytes()


def read_question(pcm: bytes) -> tuple[int, int]:
    s = np.frombuffer(pcm, "<i2").astype(float)
    return _strongest(s, RATE, 5000, 40, 32), _strongest(s, RATE, 6500, 25, TURNS)


def mark_reply(caller: int, turn: int, model: int, seconds: float) -> bytes:
    freqs = [2000 + 40 * caller, 3600 + 40 * (turn % TURNS), 600 + 100 * model]
    return _tones(freqs, seconds, REPLY_RATE, 4000).astype("<i2").tobytes()


def read_reply(pcm: bytes) -> set[tuple[int, int, int]]:
    """Every (caller, turn, model) heard, checked in 100 ms pieces."""
    s = np.frombuffer(pcm, "<i2").astype(float)
    n, heard = REPLY_RATE // 10, set()
    for start in range(0, len(s) - n + 1, n):
        piece = s[start : start + n]
        if np.sqrt(np.mean(piece**2)) > 2500:  # skip the padded edges
            heard.add(
                (
                    _strongest(piece, REPLY_RATE, 2000, 40, 32),
                    _strongest(piece, REPLY_RATE, 3600, 40, TURNS),
                    _strongest(piece, REPLY_RATE, 600, 100, len(MODELS)),
                )
            )
    return heard


# ── Stand-in services ────────────────────────────────────────────────


@dataclass
class Timing:
    stt: float = 0.1
    llm: float = 0.2
    tts: float = 0.1
    jitter: float = 0.0  # each wait is stretched by up to this factor
    clip: float = 0.6  # seconds of sound per sentence
    sentences: int = 2  # per reply


class StandIns(ThreadingHTTPServer):
    """All services on one port. The first part of the path names the model they belong to."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, timing: Timing, port: int = 0) -> None:
        self.timing = timing
        self.problems: list[str] = []
        self.requests = 0
        self.chats: dict[str, int] = {}  # Hermes chat id → caller
        self.down: set[str] = set()  # e.g. "alpha/stt": answers 503
        self.silent: set[str] = set()  # e.g. "alpha/stt": hears no words
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def problem(self, text: str) -> None:
        with self.lock:
            self.problems.append(text)


class _Handler(BaseHTTPRequestHandler):
    server: StandIns
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        pass

    def handle(self) -> None:
        try:
            super().handle()
        except ConnectionError:
            pass  # s2s hangs up on interrupted turns

    def _send(self, body: bytes, content_type: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _wait(self, seconds: float) -> None:
        time.sleep(seconds * (1 + random.random() * self.server.timing.jitter))

    def do_GET(self) -> None:
        self._send(json.dumps({"problems": self.server.problems, "requests": self.server.requests}).encode())

    def do_POST(self) -> None:
        srv = self.server
        body = self.rfile.read(int(self.headers["Content-Length"]))
        model, service, *_ = self.path.strip("/").split("/")
        name = f"{model}/{service}"
        with srv.lock:
            srv.requests += 1
        if self.headers.get("Authorization") != f"Bearer key-{model}-{service}":
            srv.problem(f"{name} got another service's key")
        if name in srv.down:
            return self._send(b"{}", code=503)
        getattr(self, f"_{service}")(model, name, body)

    def _stt(self, _model: str, name: str, body: bytes) -> None:
        start = body.index(b"RIFF") + 44
        caller, turn = read_question(body[start : start + (body.index(b"\r\n--", start) - start) // 2 * 2])
        self._wait(self.server.timing.stt)
        text = "" if name in self.server.silent else f"caller {caller} turn {turn}"
        self._send(json.dumps({"text": text, "language": "en"}).encode())

    def _llm(self, model: str, name: str, body: bytes) -> None:
        srv, request = self.server, json.loads(body)
        hermes = "messages" in request
        texts = [json.dumps(m) for m in request["messages" if hermes else "input"] if m.get("role") == "user"]
        said = [(int(c), int(t)) for text in texts for c, t in SAID.findall(text)]
        if not said:  # the warm-up
            text = {"type": "output_text", "text": "ready", "annotations": []}
            message = {"id": "o", "type": "message", "role": "assistant", "status": "completed", "content": [text]}
            answer = {"id": "r", "object": "response", "created_at": 0, "model": "m", "output": [message]}
            return self._send(json.dumps(answer).encode())
        caller, turn = said[-1]
        if {c for c, _ in said} != {caller}:
            srv.problem(f"{name}: caller {caller}'s history holds someone else's words")
        chat = self.headers.get("X-Hermes-Session-Id")
        if hermes != (chat is not None):
            srv.problem(f"{name}: Hermes chat id missing or misplaced")
        if chat is not None:
            with srv.lock:
                if srv.chats.setdefault(f"{model}:{chat}", caller) != caller:
                    srv.problems.append(f"{name}: two callers share a Hermes chat")
        self._wait(srv.timing.llm)
        words = f"caller {caller} turn {turn} asked {model}"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for sentence in [f"First, {words}. ", *[f"Next, {words}. "] * (srv.timing.sentences - 1)]:
            if hermes:
                event: dict = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
                event["choices"] = [{"index": 0, "delta": {"content": sentence}, "finish_reason": None}]
            else:
                event = {"type": "response.output_text.delta", "delta": sentence, "item_id": "i"}
                event |= {"output_index": 0, "content_index": 0, "sequence_number": 0, "logprobs": []}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
        self.wfile.write(b"data: [DONE]\n\n")

    def _tts(self, model: str, name: str, body: bytes) -> None:
        srv, request = self.server, json.loads(body)
        if request["voice"] != f"voice-{model}":
            srv.problem(f"{name} was asked for {request['voice']}")
        if request.get("response_format") != "pcm":
            srv.problem(f"{name} was not asked for raw audio")
        said = SAID.search(request["input"])
        self._wait(srv.timing.tts)
        if said is None:  # an apology from s2s itself
            return self._send(b"\0\0" * (REPLY_RATE // 5), "audio/pcm")
        if model not in request["input"]:
            srv.problem(f"{name} was asked to speak another model's reply")
        marks = mark_reply(int(said[1]), int(said[2]), MODELS.index(model), srv.timing.clip)
        self._send(marks, "audio/pcm")


def models_file(url: str, limits: dict[str, int] | None = None) -> str:
    """The models file for these stand-ins. alpha and gamma act as Hermes, beta doesn't."""
    connections, models, keys = {}, {}, []
    for model in MODELS:
        for service in ("stt", "llm", "tts"):
            kind = {"stt": "openai-stt", "tts": "openai-tts"}.get(
                service, "openai-llm" if model == "beta" else "hermes"
            )
            connections[f"{model}-{service}"] = {
                "type": kind,
                "url": f"{url}/{model}/{service}/v1",
                "api_key": f"key-{model}-{service}",
                "model": "m",
                "max_concurrent": (limits or {}).get(f"{model}-{service}", 0),
            }
        parts = {s: f"{model}-{s}" for s in ("stt", "llm", "tts")}
        models[model] = {**parts, "voice": f"voice-{model}", "stream_batch_sentences": 1}
        keys.append({"name": f"device-{model}", "key": device_key(model), "models": [model]})
    return json.dumps({"connections": connections, "models": models, "keys": keys})  # JSON is YAML


def device_key(model: str) -> str:
    return f"device-key-for-{model}-0123456789"


# ── Callers ──────────────────────────────────────────────────────────


@dataclass
class Outcome:
    turns: int = 0
    answered: int = 0
    interrupted: int = 0
    reconnects: int = 0
    first_audio: list[float] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


class Caller:
    """One device: keeps its microphone open, and checks everything it hears."""

    def __init__(self, number: int, ws_url: str, out: Outcome, seed: int, speech: np.ndarray | None = None) -> None:
        self.n, self.url, self.out, self.speech = number, ws_url, out, speech
        self.model = MODELS[number % len(MODELS)]
        self.rng = random.Random(seed * 1000 + number)
        self.turn = 0
        self.mic: list[bytes] = []
        self.audio: dict[str, bytearray] = {}

    def _problem(self, text: str) -> None:
        self.out.problems.append(f"caller {self.n} ({self.model}), turn {self.turn}: {text}")

    async def run(self, until: float, interrupts: float = 0.3, hangups: float = 0.1) -> None:
        while time.monotonic() < until:
            headers = {"Authorization": f"Bearer {device_key(self.model)}"}
            async with websockets.connect(
                f"{self.url}?model={self.model}", additional_headers=headers, max_size=None
            ) as ws:
                await self._session(ws, until, interrupts, hangups)
            self.out.reconnects += 1

    async def _session(self, ws, until: float, interrupts: float, hangups: float) -> None:
        first = json.loads(await ws.recv())
        if first["type"] != "session.created" or first["session"]["model"] != self.model:
            self._problem(f"unexpected start: {first['type']}")
            return
        vad = {"type": "server_vad", "interrupt_response": True, "silence_duration_ms": 300}
        update = {"type": "realtime", "audio": {"input": {"turn_detection": vad}}}
        await ws.send(json.dumps({"type": "session.update", "session": update}))
        mic = asyncio.create_task(self._microphone(ws))
        try:
            while time.monotonic() < until:
                self.turn += 1
                self.out.turns += 1
                self.mic = self._frames()
                interrupt = self.rng.random() < interrupts
                await asyncio.wait_for(self._listen(ws, interrupt), 20)
                if self.rng.random() < hangups:
                    return
        except asyncio.TimeoutError:
            self._problem("no answer within 20 s")
        except websockets.ConnectionClosed as exc:
            self._problem(f"disconnected: {exc}")
        finally:
            mic.cancel()

    def _frames(self) -> list[bytes]:
        pcm = mark_question(self.n, self.turn, self.speech)
        return [pcm[i : i + 2 * FRAME] for i in range(0, len(pcm) - 2 * FRAME + 1, 2 * FRAME)]

    async def _microphone(self, ws) -> None:
        due = time.monotonic()
        try:
            while True:
                frame = self.mic.pop(0) if self.mic else b"\0\0" * FRAME
                audio = base64.b64encode(frame).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))
                due = max(due + FRAME / RATE, time.monotonic() - 0.2)
                await asyncio.sleep(max(0.0, due - time.monotonic()))
        except websockets.ConnectionClosed:
            pass

    async def _listen(self, ws, interrupt: bool) -> None:
        """Follow one turn until its reply ends, or until we decide to talk over it."""
        stopped = None
        heard_turn = False  # events before our own words are still about the previous turn
        while True:
            event = json.loads(await ws.recv())
            kind = event["type"]
            if kind == "input_audio_buffer.speech_stopped":
                stopped = time.monotonic()
            elif kind.endswith("input_audio_transcription.completed"):
                heard_turn = True
                if event["transcript"] != f"caller {self.n} turn {self.turn % TURNS}":
                    self._problem(f"was understood as '{event['transcript']}'")
            elif kind == "response.output_audio.delta":
                audio = self.audio.setdefault(event["response_id"], bytearray())
                if not audio and heard_turn and stopped is not None:
                    self.out.first_audio.append(time.monotonic() - stopped)
                audio += base64.b64decode(event["delta"])
                if interrupt and heard_turn and len(audio) > REPLY_RATE:  # half a second
                    self.out.interrupted += 1
                    return
            elif kind == "response.output_audio_transcript.done":
                for caller, _turn in SAID.findall(event["transcript"]):
                    if int(caller) != self.n or self.model not in event["transcript"]:
                        self._problem(f"was shown '{event['transcript']}'")
            elif kind == "response.done":
                self._check(event["response"]["id"], event["response"]["status"], heard_turn)
                if heard_turn:
                    self.out.answered += 1
                    return
            elif kind == "error":
                self._problem(f"error {event['error']}")
                return

    def _check(self, response_id: str, status: str, current: bool) -> None:
        audio = bytes(self.audio.pop(response_id, b""))
        heard = read_reply(audio)
        turn = self.turn if current else self.turn - 1
        expected = {(self.n, turn % TURNS, MODELS.index(self.model))}
        if heard - expected:
            self._problem(f"heard {sorted(heard - expected)} (caller, turn, model)")
        if current and not heard:
            self._problem("the reply was silent")
        elif current and (status != "completed" or len(audio) < 2 * REPLY_RATE):  # two sentences: over a second
            self._problem(f"the reply was cut off ({status}, {len(audio) / 2 / REPLY_RATE:.1f} s)")


async def run_callers(ws_url: str, count: int, seconds: float, *, seed: int = 1, speech=None, **chances) -> Outcome:
    """``count`` callers that all connect at the same moment and talk for ``seconds``."""
    out, until = Outcome(), time.monotonic() + seconds
    results = await asyncio.gather(
        *(Caller(n, ws_url, out, seed, speech).run(until, **chances) for n in range(count)), return_exceptions=True
    )
    out.problems += [f"caller {n} stopped: {r!r}" for n, r in enumerate(results) if isinstance(r, BaseException)]
    return out


# ── Command line: a separate s2s process and rising load ─────────────


def _serve(timing: Timing, port: int) -> None:
    StandIns(timing, port).serve_forever()


def _serve_s2s(env: dict[str, str], log: str) -> None:
    out = os.open(log, os.O_WRONLY | os.O_CREAT)
    os.dup2(out, 1)
    os.dup2(out, 2)
    os.environ.update(env)
    sys.argv = ["s2s"]
    from speech_to_speech.s2s_pipeline import main as serve

    serve()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from realtime_loadgen import load_wav_16k_mono

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav", required=True, help="about a second of speech, 16-bit PCM")
    p.add_argument("--levels", default="1,2,4,8,16", help="callers at once (at most 32)")
    p.add_argument("--seconds", type=float, default=12, help="how long each level talks")
    p.add_argument("--interrupts", type=float, default=0.3)
    p.add_argument("--hangups", type=float, default=0.1)
    p.add_argument("--jitter", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    speech = np.frombuffer(load_wav_16k_mono(a.wav), "<i2").astype(float)
    levels = [int(x) for x in a.levels.split(",")]

    timing = Timing(jitter=a.jitter)
    fakes_port, port = _free_port(), _free_port()
    spawn = multiprocessing.get_context("spawn")
    fakes = spawn.Process(target=_serve, args=(timing, fakes_port), daemon=True)
    fakes.start()
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "models.yaml"
        config.write_text(models_file(f"http://127.0.0.1:{fakes_port}"), encoding="utf-8")
        env = {"S2S_MODELS_FILE": str(config), "S2S_MAX_SESSIONS": "64", "S2S_HOST": "127.0.0.1"}
        env |= {"S2S_PORT": str(port), "SERVER_API_KEY": "", "SPEAKER_ID_ENABLED": "0"}
        log = Path(folder) / "s2s.log"
        server = spawn.Process(target=_serve_s2s, args=(env, str(log)), daemon=True)
        server.start()
        bad = 0
        try:
            _wait_for(port, server)
            ideal = timing.stt + timing.llm + timing.tts
            print(f"The stand-ins alone need {ideal:.2f} s before the first sound.\n")
            print("callers  turns  answered  interrupted  reconnects  first audio p50/p95 (s)  problems")
            for level in levels:
                out = asyncio.run(
                    run_callers(
                        f"ws://127.0.0.1:{port}/v1/realtime",
                        level,
                        a.seconds,
                        seed=a.seed,
                        speech=speech,
                        interrupts=a.interrupts,
                        hangups=a.hangups,
                    )
                )
                with urllib.request.urlopen(f"http://127.0.0.1:{fakes_port}/") as r:  # noqa: S310 (local)
                    out.problems += json.load(r)["problems"]
                quantiles = statistics.quantiles(out.first_audio, n=20) if len(out.first_audio) > 1 else [0.0] * 19
                bad += len(out.problems)
                print(
                    f"{level:>7}  {out.turns:>5}  {out.answered:>8}  {out.interrupted:>11}  {out.reconnects:>10}"
                    f"  {quantiles[9]:>11.2f} / {quantiles[18]:<8.2f}  {len(out.problems):>8}"
                )
                for problem in out.problems[:10]:
                    print(f"         {problem}")
        finally:
            server.terminate()
            server.join(10)
            fakes.terminate()
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        errors = [line for line in lines if " ERROR " in line or "Traceback" in line]
    print(f"\ns2s logged {len(errors)} errors")
    for line in errors[:10]:
        print(f"  {line[:200]}")
    return 1 if bad or errors else 0


def _wait_for(port: int, server: multiprocessing.process.BaseProcess) -> None:
    import socket

    for _ in range(600):
        if not server.is_alive():
            raise SystemExit("s2s did not start")
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise SystemExit("s2s did not start within 60 s")


if __name__ == "__main__":
    raise SystemExit(main())
