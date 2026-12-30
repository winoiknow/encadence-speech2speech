# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Decides at the start where the models come from, and whether the management API runs."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

from speech_to_speech.certificates import Certificates, SetupError
from speech_to_speech.management.api import Management
from speech_to_speech.management.store import MIN_SECRET, Store, StoreError, is_set_up
from speech_to_speech.model_catalog import CatalogSource, Problem, load_catalog, read_models_file

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8766


def database_path(env: Mapping[str, str]) -> str:
    return str(Path(env.get("S2S_DATA_DIR") or "/data") / "s2s.db")


def _switch(env: Mapping[str, str]) -> bool:
    text = env.get("UNIFIED_SYSTEM_ACCESS", "").strip().lower()
    if text not in ("", "true", "false"):
        raise StoreError("UNIFIED_SYSTEM_ACCESS must be True or False")
    return text == "true"


def prepare(env: Mapping[str, str], server_api_key: str | None) -> tuple[CatalogSource | None, Management | None]:
    """The switch opens the API, and the first time also makes the database. From then on the
    database is used even with the switch off: the file could bring revoked keys back."""
    on, path, file = _switch(env), database_path(env), env.get("S2S_MODELS_FILE") or None
    exists = is_set_up(path)
    try:
        certificates = Certificates.from_env(env)
    except SetupError as exc:
        raise StoreError(str(exc)) from None
    if not on and not exists:
        if certificates:
            logger.warning("MTLS_PROXY_SECRET does nothing without the database. See docs/CERTIFICATES.md")
        return load_catalog(file, server_api_key), None

    management_key = env.get("MANAGEMENT_API_KEY", "").strip()
    if on and len(management_key) < MIN_SECRET:
        raise StoreError(f"MANAGEMENT_API_KEY must be at least {MIN_SECRET} characters (try: openssl rand -hex 32)")
    secrets_key = env.get("S2S_SECRETS_KEY", "").strip()
    try:
        if exists:
            store = Store(path, secrets_key, certificates)
            if file:
                logger.info("The models come from the database %s; %s isn't used any more", path, file)
        else:
            spec = read_models_file(file, server_api_key) if file else None
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            store = Store.create(path, secrets_key, spec, certificates)
            logger.info("Made the database %s%s", path, f" from {file}" if file else ", without any models yet")
    except Problem as exc:
        raise StoreError(f"{path}: {exc.message}") from None
    except OSError as exc:
        raise StoreError(f"{path}: {exc.strerror}") from None
    logger.info("Models: %s", ", ".join(store.snapshot().model_names) or "none")
    if not on:
        return store, None
    try:
        port = int(env.get("MANAGEMENT_PORT") or DEFAULT_PORT)
        return store, Management(store, management_key, env.get("MANAGEMENT_LISTEN_HOST") or "127.0.0.1", port)
    except (OSError, ValueError) as exc:
        raise StoreError(f"The management port can't be opened: {exc}") from None
