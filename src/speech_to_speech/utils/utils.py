# Copyright 2024 The HuggingFace Inc. team
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.
#
# Modifications Copyright 2026 winoiknow (Eric Alborn, Anteon Group)

import uuid


def _generate_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def short_sid(session_id: str) -> str:
    """A compact, human-attributable tag for a session id.

    Our ids are ``"{prefix}_{hex}"`` (e.g. ``session_2f1c…``), so ``[:8]`` would
    just yield the constant prefix. Take the first 8 chars of the random tail
    instead — enough to disambiguate sessions in thread names and log lines."""
    return session_id.rsplit("_", 1)[-1][:8]
