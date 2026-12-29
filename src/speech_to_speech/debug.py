# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Single lever for the verbose diagnostic logging added while debugging the
AVA/Asterisk barge-in + audio-rate issues.

Set ``DEBUG_MODE=on`` in the environment (.env) to re-enable the per-second VAD
heartbeat, per-chunk drop logging, and the chatty TTS-stream timing lines.
Default is off, so production stays quiet without losing the instrumentation.
"""

from __future__ import annotations

import os

from rich.console import Console

DEBUG_MODE: bool = os.environ.get("DEBUG_MODE", "off").strip().lower() in (
    "on",
    "1",
    "true",
    "yes",
)

# What people say and what the assistant answers stays out of the log unless this is on.
LOG_SPEECH: bool = os.environ.get("LOG_SPEECH", "off").strip().lower() in ("on", "1", "true", "yes")

_console = Console()


def print_speech(role: str, text: str) -> None:
    """Print one line of the conversation, only with ``LOG_SPEECH=on``."""
    if LOG_SPEECH:
        _console.print(f"{role}: {text}", style="yellow" if role == "USER" else "green", markup=False, highlight=False)
