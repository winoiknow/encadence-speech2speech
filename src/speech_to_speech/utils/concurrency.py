# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.
#
# Multi-session Phase D3: per-service concurrency caps. N realtime sessions can
# drive up to N concurrent turns into the same shared STT/TTS/LLM endpoints. A
# process-wide semaphore per service lets s2s degrade fairly (queue) instead of
# melting an endpoint, while the default (0 = unlimited) preserves exactly
# today's single-session behavior. The real capacity knob is still the external
# service's own concurrency (Whisper batch slots, TTS workers, Hermes workers);
# see REMOTE_SETUP.md / docs/LATENCY.md before raising these.

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator

logger = logging.getLogger(__name__)


def _cap(env_var: str) -> int:
    """Parse a concurrency cap from the environment. Missing/invalid/<=0 → 0
    (unlimited), so a typo can never accidentally throttle a deployment."""
    try:
        return max(0, int(os.getenv(env_var, "0")))
    except ValueError:
        logger.warning("%s is not an integer; treating as 0 (unlimited)", env_var)
        return 0


# How long a turn waits for a free slot before it gives up.
DEFAULT_WAIT_S = 10.0
_POLL_S = 0.05


class ServiceBusy(Exception):
    """No slot became free in time."""


class WaitCancelled(Exception):
    """The turn was interrupted, or its session ended, while waiting for a slot."""


class ConcurrencyLimiter:
    """Cap on concurrent in-flight calls to one shared service.

    ``limit <= 0`` is unlimited: acquire/release/slot become no-ops, so there is
    zero overhead and byte-for-byte today's behavior when caps are unset. With a
    positive limit, callers over the cap wait up to ``wait_s`` for a slot, then get
    :class:`ServiceBusy`, so a slow service can't hold a turn forever."""

    def __init__(self, name: str, limit: int, wait_s: float = DEFAULT_WAIT_S) -> None:
        self.name = name
        self.wait_s = wait_s
        self.limit = limit if limit and limit > 0 else 0
        self._sem = threading.BoundedSemaphore(self.limit) if self.limit else None

    def acquire(self, should_stop: Callable[[], bool] | None = None) -> None:
        """Take a slot. ``should_stop`` is polled so an interrupted turn stops waiting."""
        if self._sem is None or self._sem.acquire(blocking=False):
            return
        logger.info("%s: all %d slots in use, waiting", self.name, self.limit)
        deadline = time.monotonic() + self.wait_s
        while not self._sem.acquire(timeout=_POLL_S):
            if should_stop is not None and should_stop():
                raise WaitCancelled(self.name)
            if time.monotonic() >= deadline:
                raise ServiceBusy(f"{self.name}: no free slot within {self.wait_s:g} s")

    def release(self) -> None:
        if self._sem is None:
            return
        try:
            self._sem.release()
        except ValueError:
            # Defensive: a BoundedSemaphore raises on over-release. A cap must
            # never be the thing that crashes a handler, so swallow it.
            logger.debug("%s limiter over-release ignored", self.name)

    @contextmanager
    def slot(self, should_stop: Callable[[], bool] | None = None) -> Iterator[None]:
        self.acquire(should_stop)
        try:
            yield
        finally:
            self.release()


# Process-global singletons shared across every per-session handler instance that has
# no limiter of its own (each connection in the models file does).
# Sized once from the environment at import.
STT_LIMITER = ConcurrencyLimiter("STT", _cap("STT_MAX_CONCURRENCY"))
TTS_LIMITER = ConcurrencyLimiter("TTS", _cap("TTS_MAX_CONCURRENCY"))
LLM_LIMITER = ConcurrencyLimiter("LLM", _cap("LLM_MAX_CONCURRENCY"))
