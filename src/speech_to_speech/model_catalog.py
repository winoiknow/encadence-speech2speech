# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Several models on one server, read from an optional YAML file (docs/MODELS.md).

A *connection* is one LLM, STT or TTS service. A *model* combines three of them with a
voice. A *key* belongs to one device and lists the models it may use. Without the file
there is one model, from the environment.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Optional, Protocol, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, ValidationError

from speech_to_speech.certificates import Certificates, Shown
from speech_to_speech.speaker_id.allowed_speakers import AllowedSpeakers
from speech_to_speech.utils.concurrency import DEFAULT_WAIT_S, ConcurrencyLimiter

if TYPE_CHECKING:
    from speech_to_speech.s2s_pipeline import ParsedArguments

logger = logging.getLogger(__name__)

MIN_KEY_LENGTH = 24


class ModelsFileError(Exception):
    """The models file can't be used. The message never contains a key."""


class Problem(ValueError):
    """A connection or model that can't work. ``field`` says which setting is wrong."""

    def __init__(self, field: str | None, message: str) -> None:
        super().__init__(message)
        self.field, self.message = field, message


# ── File format ──────────────────────────────────────────────────────

# Devices send the name in a URL, so no spaces or slashes.
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
Url = Annotated[str, StringConstraints(pattern=r"^https?://\S+$")]
WsUrl = Annotated[str, StringConstraints(pattern=r"^wss?://\S+$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Connection(_Strict):
    api_key: SecretStr = SecretStr("")
    max_concurrent: int = Field(default=0, ge=0)  # 0 = no limit
    max_wait_s: float = Field(default=DEFAULT_WAIT_S, gt=0)
    timeout_s: Optional[float] = Field(default=None, gt=0)
    # Refuse to reach into the local network: for addresses that someone other than an admin entered.
    public_only: bool = False


class OpenAISTT(_Connection):
    type: Literal["openai-stt"]
    url: Url
    model: Text = "whisper-1"
    language: Text = "en"


class OpenAILLM(_Connection):
    type: Literal["openai-llm"]
    url: Url
    model: Text


class Hermes(_Connection):
    type: Literal["hermes"]
    url: Url
    model: Text = "hermes-agent"


class OpenAITTS(_Connection):
    type: Literal["openai-tts"]
    url: Url
    model: Text = "tts-1"
    path: Text = "/v1/audio/speech"
    sample_rate: Optional[int] = Field(default=None, ge=4000, le=192000)


class MiniMax(_Connection):
    type: Literal["minimax"]
    url: WsUrl = "wss://api.minimax.io/ws/v1/t2a_v2"
    model: Text = "speech-02-turbo"
    group_id: str = ""


class ElevenLabs(_Connection):
    type: Literal["elevenlabs"]
    url: Url = "https://api.elevenlabs.io"
    model: Text = "eleven_flash_v2_5"
    output_format: Text = "pcm_16000"


Connection = Annotated[Union[OpenAISTT, OpenAILLM, Hermes, OpenAITTS, MiniMax, ElevenLabs], Field(discriminator="type")]


class Model(_Strict):
    llm: str
    stt: str
    tts: str
    voice: Text
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    # Whose names the LLM may be told: "all", or a list of names. Default: nobody's.
    speakers: Union[Literal["all"], list[Text]] = Field(default_factory=list)
    stream_batch_sentences: Optional[int] = Field(default=None, ge=1)
    # Whether devices must prove themselves with a certificate too. Needs the database.
    certificates: Literal["off", "optional", "required"] = "off"


class Key(_Strict):
    name: Text
    key: SecretStr
    models: list[str] = Field(min_length=1)


class ModelsFile(_Strict):
    connections: dict[Name, Connection]
    models: dict[Name, Model] = Field(min_length=1)
    keys: list[Key] = Field(min_length=1)


# ── Catalog ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DeviceKey:
    name: str
    models: tuple[str, ...]
    key_hash: bytes
    # Only from the database:
    id: str = ""
    certificate: str | None = None  # the name of the certificate it's tied to

    def choose(self, requested: str | None) -> str | None:
        """The model to use: the requested one if allowed, the first if none was named."""
        if not requested:
            return self.models[0]
        return requested if requested in self.models else None


@dataclass(frozen=True)
class Uses:
    """What an open connection was started with, to notice when that changes."""

    key_id: str
    key_hash: bytes
    model_id: str
    settings: str
    certificate: Shown | None = None


class CatalogSource(Protocol):
    """Where the models come from: the file, or the database, where they can change."""

    live: bool
    certificates: Certificates | None

    def snapshot(self) -> ModelCatalog: ...

    def key_used(self, key_id: str) -> None: ...

    def use_certificate(self, key_id: str, shown: Shown | None, required: bool) -> bool: ...

    def certificate_name(self, key_id: str, shown: Shown | None) -> str: ...

    def revoke_certificates(self, serials: set[str]) -> None: ...


def hash_key(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class ModelCatalog:
    """Models that were checked and are ready to use. Never changes, and is shared by every
    session. The database makes a new one after each change (management/store.py)."""

    live = False
    certificates: Certificates | None = None

    def __init__(
        self,
        connections: Mapping[str, _Connection],
        models: Mapping[str, Model],
        keys: Iterable[DeviceKey],
        *,
        ids: Mapping[str, str] | None = None,
        limiters: Mapping[str, ConcurrencyLimiter] | None = None,
        revoked: frozenset[str] = frozenset(),
    ) -> None:
        """``ids`` has the lasting ID of each model name. ``limiters`` are ones to keep using."""
        self._connections = connections
        self._models = models
        self._keys = list(keys)
        self._ids = ids or {}
        self._revoked = revoked
        # One limiter per connection, shared by every model and session that uses it.
        self._limiters = {
            name: (limiters or {}).get(name) or ConcurrencyLimiter(name, c.max_concurrent, c.max_wait_s)
            for name, c in connections.items()
        }

    @classmethod
    def from_file(cls, spec: ModelsFile) -> ModelCatalog:
        keys = [DeviceKey(k.name, tuple(k.models), hash_key(k.key.get_secret_value())) for k in spec.keys]
        return cls(spec.connections, spec.models, keys)

    def snapshot(self) -> ModelCatalog:
        return self

    def key_used(self, key_id: str) -> None:
        """Only the database keeps track of that."""

    def use_certificate(self, key_id: str, shown: Shown | None, required: bool) -> bool:
        raise NotImplementedError  # needs the database, so the models file can't turn certificates on

    def certificate_name(self, key_id: str, shown: Shown | None) -> str:
        raise NotImplementedError

    def revoke_certificates(self, serials: set[str]) -> None:
        raise NotImplementedError

    def certificate_rule(self, model_name: str) -> Literal["off", "optional", "required"]:
        return self._models[model_name].certificates

    def _settings(self, model_name: str) -> str:
        """A fingerprint of everything a session on this model depends on. Names don't count."""
        model = self._models[model_name]
        parts: list[Any] = [model.model_dump(exclude={"llm", "stt", "tts"})]
        for name in (model.llm, model.stt, model.tts):
            connection = self._connections[name]
            parts.append({**connection.model_dump(), "api_key": connection.api_key.get_secret_value()})
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def uses(self, device: DeviceKey, model_name: str, certificate: Shown | None = None) -> Uses | None:
        if model_name not in self._ids:
            return None  # from the file, which doesn't change
        return Uses(device.id, device.key_hash, self._ids[model_name], self._settings(model_name), certificate)

    def standing(self, uses: Uses) -> Literal["current", "changed", "revoked", "certificate"]:
        """Whether a connection may go on. "changed" means it has old settings, and "certificate"
        that the one it came with isn't good enough any more."""
        key = next((k for k in self._keys if k.id == uses.key_id and k.key_hash == uses.key_hash), None)
        name = next((n for n, model_id in self._ids.items() if model_id == uses.model_id), None)
        if key is None or name not in key.models:
            return "revoked"
        if self._models[name].certificates != "off":
            shown = uses.certificate
            if shown and shown.serial in self._revoked:
                return "certificate"
            # Tied to a certificate since: whoever connected with the key alone has to go.
            if key.certificate and (shown is None or shown.name != key.certificate):
                return "certificate"
        return "current" if self._settings(name) == uses.settings else "changed"

    @property
    def model_names(self) -> list[str]:
        return list(self._models)

    def authenticate(self, token: str) -> DeviceKey | None:
        """The device this key belongs to. Every key is compared, so timing tells nothing."""
        digest, found = hash_key(token), None
        for key in self._keys:
            if hmac.compare_digest(key.key_hash, digest):
                found = key
        return found

    def one_model_per_llm(self) -> list[str]:
        return list({model.llm: name for name, model in reversed(list(self._models.items()))}.values())

    def limit_speakers(self, model_name: str, client: Any | None) -> Any | None:
        """The speaker-id client, reduced to the names this model may see."""
        allowed = self._models[model_name].speakers
        if client is None or allowed == "all":
            return client
        return AllowedSpeakers(client, allowed) if allowed else None

    def apply(self, model_name: str, base: ParsedArguments) -> ParsedArguments:
        """A copy of the server's settings with this model's services filled in.

        Addresses, keys and service models always come from the file. Nothing falls back
        to the environment, where it could send one service's key to another.
        """
        args = type(base)(**{f.name: copy.copy(getattr(base, f.name)) for f in fields(base)})
        model = self._models[model_name]

        stt: Any = self._connections[model.stt]
        self._fill(
            args.remote_openai_stt_handler_kwargs,
            model.stt,
            stt,
            base_url=_without_v1(stt.url),
            model=stt.model,
            language=stt.language,
        )

        llm: Any = self._connections[model.llm]
        self._fill(
            args.responses_api_language_model_handler_kwargs,
            model.llm,
            llm,
            timeout_field="request_timeout_s",
            base_url=llm.url,
            model_name=llm.model,
            backend_hermes=llm.type == "hermes",
            warm_up=False,  # done once at startup, see HandlerFactory.prewarm_models
        )
        if model.stream_batch_sentences is not None:
            args.responses_api_language_model_handler_kwargs.stream_batch_sentences = model.stream_batch_sentences

        tts: Any = self._connections[model.tts]
        if tts.type == "openai-tts":
            args.module_kwargs.tts = "openai-remote"
            self._fill(
                args.remote_openai_tts_handler_kwargs,
                model.tts,
                tts,
                base_url=_without_v1(tts.url),
                model=tts.model,
                path=tts.path,
                source_sample_rate=tts.sample_rate,
                voice=model.voice,
                speed=model.speed,
            )
        elif tts.type == "minimax":
            args.module_kwargs.tts = "minimax"
            self._fill(
                args.minimax_tts_handler_kwargs,
                model.tts,
                tts,
                ws_url=tts.url,
                model=tts.model,
                group_id=tts.group_id,
                voice_id=model.voice,
                speed=model.speed,
            )
        else:
            args.module_kwargs.tts = "elevenlabs"
            self._fill(
                args.elevenlabs_tts_handler_kwargs,
                model.tts,
                tts,
                base_url=tts.url,
                model_id=tts.model,
                output_format=tts.output_format,
                voice_id=model.voice,
            )
        return args

    def _fill(
        self, kwargs: Any, name: str, connection: _Connection, *, timeout_field: str = "timeout", **values: Any
    ) -> None:
        # The OpenAI client refuses an empty key, and would otherwise read OPENAI_API_KEY.
        values["api_key"] = connection.api_key.get_secret_value() or "sk-unused"
        values["limiter"] = self._limiters[name]
        values["public_only"] = connection.public_only
        if connection.timeout_s is not None:
            values[timeout_field] = connection.timeout_s
        vars(kwargs).update(values)


def _without_v1(url: str) -> str:
    """The STT and TTS handlers add /v1 themselves; accept addresses with or without it."""
    return re.sub(r"/v1/?$", "", url).rstrip("/")


# ── Loading ──────────────────────────────────────────────────────────


class _Loader(yaml.SafeLoader):
    """SafeLoader that refuses a name used twice, where YAML silently keeps the last."""


def _mapping(loader: _Loader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: set[str] = set()
    for key_node, _ in node.value:
        if key_node.value in seen:
            raise ModelsFileError(f"line {key_node.start_mark.line + 1}: '{key_node.value}' appears twice")
        seen.add(key_node.value)
    return loader.construct_mapping(node, deep=True)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(value: Any) -> Any:
    """Replace ${NAME} with the environment variable, so keys can stay in .env."""
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def lookup(match: re.Match[str]) -> str:
        found = os.environ.get(match[1])
        if not found:
            raise ModelsFileError(f"${{{match[1]}}} is not set in the environment")
        return found

    return _VARIABLE.sub(lookup, value)


_KINDS = {"llm": {"openai-llm", "hermes"}, "stt": {"openai-stt"}, "tts": {"openai-tts", "minimax", "elevenlabs"}}


def check_connection(conn: Any) -> None:
    if conn.public_only and not conn.url.startswith(("https://", "wss://")):
        raise Problem("url", "The address must start with https:// or wss://.")
    if conn.type in ("hermes", "minimax", "elevenlabs") and not conn.api_key.get_secret_value():
        raise Problem("api_key", f"{conn.type} needs an api_key")
    if conn.type == "elevenlabs" and not re.fullmatch(r"pcm_\d+|ulaw_8000", conn.output_format):
        raise Problem("output_format", "output_format must be 'pcm_<rate>' or 'ulaw_8000'")


def check_model(model: Model, connections: Mapping[str, Any]) -> None:
    for role, kinds in _KINDS.items():
        name = getattr(model, role)
        target = connections.get(name)
        if target is None:
            raise Problem(role, f"there is no connection '{name}'")
        if target.type not in kinds:
            raise Problem(role, f"'{name}' is a {target.type} connection")
    if connections[model.tts].type == "elevenlabs" and model.speed != 1.0:
        raise Problem("speed", "not supported with elevenlabs")


def _check(spec: ModelsFile, server_api_key: str | None) -> None:
    for name, conn in spec.connections.items():
        try:
            check_connection(conn)
        except Problem as exc:
            raise ModelsFileError(f"connections.{name}: {exc.message}") from None
    for name, model in spec.models.items():
        try:
            check_model(model, spec.connections)
        except Problem as exc:
            raise ModelsFileError(f"models.{name}.{exc.field}: {exc.message}") from None
    names: set[str] = set()
    tokens = {server_api_key} if server_api_key else set()
    for key in spec.keys:
        token = key.key.get_secret_value()
        if key.name in names:
            raise ModelsFileError(f"keys: the name '{key.name}' appears twice")
        if len(token) < MIN_KEY_LENGTH:
            raise ModelsFileError(f"keys: the key of '{key.name}' is shorter than {MIN_KEY_LENGTH} characters")
        if token in tokens:
            raise ModelsFileError(f"keys: '{key.name}' uses a key that is already in use")
        names.add(key.name)
        tokens.add(token)
        for wanted in key.models:
            if wanted not in spec.models:
                raise ModelsFileError(f"keys: '{key.name}' lists the model '{wanted}', which doesn't exist")


def read_models_file(path: str, server_api_key: str | None = None) -> ModelsFile:
    """Read and check the models file. Anything wrong with it raises ModelsFileError."""
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)  # noqa: S506 (a SafeLoader)
        spec = ModelsFile.model_validate(_expand(data))
        _check(spec, server_api_key)
    except OSError as exc:
        raise ModelsFileError(f"can't read the models file {path}: {exc.strerror}") from None
    except UnicodeDecodeError:
        raise ModelsFileError(f"{path}: not a UTF-8 text file") from None
    except yaml.YAMLError as exc:
        # The full message quotes the line, which may hold a key.
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}: " if mark else ""
        raise ModelsFileError(f"{path}: {where}not valid YAML") from None
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False, include_context=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "file"
        raise ModelsFileError(f"{path}: {where}: {first['msg']}") from None
    except ModelsFileError as exc:
        raise ModelsFileError(f"{path}: {exc}") from None
    logger.info("Models file %s: %s; %d device keys", path, ", ".join(spec.models), len(spec.keys))
    return spec


def load_catalog(path: str | None, server_api_key: str | None = None) -> ModelCatalog | None:
    """The models of the file, or None if no file is configured."""
    if not path:
        return None
    spec = read_models_file(path, server_api_key)
    for name, model in spec.models.items():
        if model.certificates != "off":
            raise ModelsFileError(f"models.{name}.certificates: needs the database, see docs/CERTIFICATES.md")
    return ModelCatalog.from_file(spec)
