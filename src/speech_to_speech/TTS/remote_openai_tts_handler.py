# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

from __future__ import annotations

import logging
from threading import Event
from time import perf_counter
from typing import Iterator

import httpx

from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.debug import DEBUG_MODE, print_speech
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.handler_types import TTSIn, TTSOut
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, EndOfResponse, TTSInput
from speech_to_speech.TTS.pcm_stream import PCMStreamChunker
from speech_to_speech.utils.concurrency import TTS_LIMITER, ConcurrencyLimiter, ServiceBusy, WaitCancelled
from speech_to_speech.utils.public_only import http_client

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # int16
CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz — small chunks keep outbound pacing smooth
CHUNK_BYTES = CHUNK_SAMPLES * BYTES_PER_SAMPLE

STREAM_PATH = "/v1/audio/speech/stream"
STANDARD_RATE = 24000  # what OpenAI's own endpoint returns for "pcm"


class RemoteOpenAITTSHandler(BaseHandler[TTSIn, TTSOut]):
    """
    Streams int16 mono PCM from a remote OpenAI-compatible TTS endpoint: POST ``path``,
    either /v1/audio/speech/stream or OpenAI's own /v1/audio/speech, which is asked for
    raw ``pcm``. The output rate is taken from the ``X-Sample-Rate`` response header
    (falling back to ``source_sample_rate``) and resampled to the 16 kHz pipeline rate
    only if they differ; assuming the wrong rate would turn the audio into noise.

    Audio is yielded as it arrives, so playback starts on the first bytes rather
    than when the whole clip has been synthesised.

    The upstream HTTP connection is closed immediately when a barge-in is detected
    (cancel_scope.is_stale), preventing wasted bandwidth and latency.
    """

    def setup(
        self,
        should_listen: Event,
        base_url: str = "http://localhost:8880",
        api_key: str = "sk-unused",
        voice: str = "default",
        model: str = "tts-1",
        timeout: float = 60.0,
        source_sample_rate: int | None = None,  # None: 24000 on the standard path, else 16000
        speed: float = 1.0,
        gen_kwargs: dict | None = None,  # accepted for pipeline compatibility, unused
        cancel_scope: CancelScope | None = None,
        path: str = STREAM_PATH,
        limiter: ConcurrencyLimiter | None = None,
        public_only: bool = False,
    ) -> None:
        self.limiter = limiter or TTS_LIMITER
        self.standard = path.rstrip("/").endswith("/speech")
        self.should_listen = should_listen
        self.cancel_scope = cancel_scope
        self.voice = voice
        self.model = model
        self.source_sample_rate = source_sample_rate or (STANDARD_RATE if self.standard else SAMPLE_RATE)
        self.speed = speed
        self.stream_endpoint = base_url.rstrip("/") + "/" + path.strip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout
        self._client = http_client(public_only, timeout=self.timeout)
        logger.info(
            "RemoteOpenAITTSHandler ready → %s (voice=%s, model=%s, source_rate=%d→%d Hz)",
            self.stream_endpoint,
            self.voice,
            self.model,
            self.source_sample_rate,
            SAMPLE_RATE,
        )

    def _stop_waiting(self, gen: int | None) -> bool:
        """True once the turn waiting for a slot was interrupted or its session ended."""
        stale = gen is not None and self.cancel_scope is not None and self.cancel_scope.is_stale(gen)
        return stale or self.stop_event.is_set()

    def process(self, tts_input: TTSIn) -> Iterator[TTSOut]:
        if isinstance(tts_input, EndOfResponse):
            yield AUDIO_RESPONSE_DONE
            return

        assert isinstance(tts_input, TTSInput)

        gen = tts_input.gen
        if self.cancel_scope is not None:
            if gen is None:
                gen = self.cancel_scope.generation
            elif self.cancel_scope.is_stale(gen):
                return  # left over from a reply that was interrupted
        text = tts_input.text.strip()
        if not text:
            return

        print_speech("ASSISTANT", text)
        logger.debug("RemoteOpenAITTS: synthesising %d chars", len(text))

        payload: dict[str, object] = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            # Send speed explicitly so we never inherit the endpoint's DEFAULT_SPEED
            # (a sub-1.0 value there produced slow, stretched, low-pitched audio).
            "speed": self.speed,
        }
        if self.standard:
            payload["response_format"] = "pcm"  # the default there is mp3
        pipeline_start = perf_counter()
        first_chunk = True
        raw_total = 0  # total bytes read off the socket
        src_rate = self.source_sample_rate  # overridden by the endpoint's X-Sample-Rate header if present

        try:
            # Cap concurrent in-flight TTS streams across all sessions (no-op
            # unless TTS_MAX_CONCURRENCY is set); the slot is held for the whole
            # stream, since the synthesis cost spans the streaming response.
            with (
                self.limiter.slot(lambda: self._stop_waiting(gen)),
                self._client.stream(
                    "POST",
                    self.stream_endpoint,
                    headers={**self.headers, "Content-Type": "application/json"},
                    json=payload,
                ) as response,
            ):
                response.raise_for_status()
                # Trust the endpoint's declared rate over our configured default: with
                # the wrong rate the audio is unintelligible.
                hdr_rate = response.headers.get("X-Sample-Rate")
                if hdr_rate:
                    try:
                        parsed_rate = int(hdr_rate)
                        # Sanity-bound: a corrupt header must not trigger an
                        # absurd resample ratio that turns the clip into noise.
                        if 4000 <= parsed_rate <= 192000:
                            src_rate = parsed_rate
                        else:
                            logger.warning(
                                "RemoteOpenAITTS: implausible X-Sample-Rate %r; using %d", hdr_rate, src_rate
                            )
                    except (ValueError, TypeError):
                        logger.warning("RemoteOpenAITTS: bad X-Sample-Rate header %r; using %d", hdr_rate, src_rate)
                if DEBUG_MODE:
                    logger.info(
                        "RemoteOpenAITTS: stream opened (gen=%s, scope_gen=%s, src_rate=%d Hz, entering iter_bytes loop)",
                        gen,
                        self.cancel_scope.generation if self.cancel_scope else None,
                        src_rate,
                    )

                chunker = PCMStreamChunker(src_rate, SAMPLE_RATE, CHUNK_SAMPLES)
                for raw in response.iter_bytes():
                    raw_total += len(raw)
                    # Check cancellation before processing each received chunk
                    if gen is not None and self.cancel_scope is not None and self.cancel_scope.is_stale(gen):
                        logger.info(
                            "RemoteOpenAITTS: ABORT on is_stale (captured gen=%s, current scope_gen=%s) "
                            "after %d bytes read — barge-in, closing upstream stream",
                            gen,
                            self.cancel_scope.generation,
                            raw_total,
                        )
                        return

                    if first_chunk:
                        if DEBUG_MODE:
                            logger.info(
                                "RemoteOpenAITTS: time-to-first-byte %.3fs (first %d bytes, header=%r) "
                                "— %r means WAV/RIFF container (NOT raw int16 PCM); frombuffer will "
                                "mis-parse the 44-byte header as samples",
                                perf_counter() - pipeline_start,
                                len(raw),
                                raw[:4],
                                b"RIFF",
                            )
                        first_chunk = False

                    yield from chunker.feed(raw)

                yield from chunker.finish()

                if DEBUG_MODE:
                    logger.info(
                        "RemoteOpenAITTS: stream done — %d bytes @ %d Hz → %d samples @ %d Hz (%.2fs audio)",
                        raw_total,
                        src_rate,
                        chunker.samples_out,
                        SAMPLE_RATE,
                        chunker.samples_out / SAMPLE_RATE,
                    )

        except WaitCancelled:
            return
        except (httpx.HTTPError, ServiceBusy) as exc:
            # Audio already yielded stays queued; only the rest of the clip is lost.
            logger.error("RemoteOpenAITTS request failed after %d bytes: %s", raw_total, exc)

    def cleanup(self) -> None:
        self._client.close()
