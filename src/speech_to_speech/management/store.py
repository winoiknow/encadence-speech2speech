# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Connections, models and device keys in a database, so they can change while s2s runs.

Every change is checked as a whole before it's saved, and then becomes a new ModelCatalog.
Device keys are stored as hashes. The services' own keys are encrypted with S2S_SECRETS_KEY.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from pydantic import TypeAdapter, ValidationError

from speech_to_speech.certificates import Certificates, Refused, Shown
from speech_to_speech.model_catalog import (
    Connection,
    DeviceKey,
    Model,
    ModelCatalog,
    ModelsFile,
    Problem,
    check_connection,
    check_model,
    hash_key,
)
from speech_to_speech.utils.concurrency import ConcurrencyLimiter

logger = logging.getLogger(__name__)

VERSION = 2
MIN_SECRET = 32

SCHEMA = """
CREATE TABLE items (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, owner TEXT, revision INTEGER NOT NULL DEFAULT 1,
  data TEXT NOT NULL,  -- the other settings, as JSON
  secret BLOB,         -- connection: its API key, encrypted. key: its hash
  last_used TEXT,
  cert_name TEXT, cert_serial TEXT, cert_since TEXT,  -- key: the certificate it's tied to
  UNIQUE (kind, name)
);
CREATE TABLE blocked (person TEXT PRIMARY KEY);
CREATE TABLE revoked (serial TEXT PRIMARY KEY);
"""

# From the version before
UPGRADES = {
    2: """
ALTER TABLE items ADD COLUMN cert_name TEXT;
ALTER TABLE items ADD COLUMN cert_serial TEXT;
ALTER TABLE items ADD COLUMN cert_since TEXT;
CREATE TABLE revoked (serial TEXT PRIMARY KEY);
UPDATE items SET data = json_set(data, '$.certificates', 'off') WHERE kind = 'model';
"""
}

CONNECTION, MODEL, KEY = "connection", "model", "key"
ROLES = ("llm", "stt", "tts")
# Devices send a model's name in an address. Key names are only shown.
SIMPLE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
PERSON = re.compile(r"[A-Za-z0-9_.:-]{1,64}")

NO_SUCH_SETTING = "There's no such setting, or it can't be changed."

_connection: TypeAdapter[Any] = TypeAdapter(Connection)


class StoreError(Exception):
    """The database can't be used."""


class NotFound(Exception):
    pass


class Conflict(Exception):
    def __init__(self, code: str, message: str, items: list[str] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.items = code, message, items or []


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_set_up(path: str) -> bool:
    """Whether there is a finished database, and not a half-made one from a crash."""
    if not os.path.exists(path):
        return False
    db = sqlite3.connect(path)
    try:
        return bool(db.execute("PRAGMA user_version").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        raise StoreError(f"{path} can't be read: {exc}") from None
    finally:
        db.close()


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _problem(exc: ValidationError) -> Problem:
    first = exc.errors(include_input=False, include_url=False, include_context=False)[0]
    if first["type"].startswith("union_tag"):
        return Problem("type", "That isn't a type of connection s2s knows.")
    # A connection's errors start with its type.
    where = [str(p) for p in first["loc"] if not re.fullmatch(r"openai-\w+|hermes|minimax|elevenlabs", str(p))]
    field = where[0] if where else None
    message = first["msg"].removeprefix("Value error, ")
    if first["type"] == "extra_forbidden":
        message = NO_SUCH_SETTING
    elif first["type"] == "missing":
        message = "This is needed."
    return Problem(field, message[:1].upper() + message[1:])


class Store:
    live = True

    def __init__(self, path: str, secrets_key: str, certificates: Certificates | None = None) -> None:
        self.certificates = certificates
        self._cipher = self._cipher_for(secrets_key)
        self._lock = threading.RLock()
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
        self._db = sqlite3.connect(path, isolation_level=None, timeout=5, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > VERSION:
            raise StoreError(f"{path} was made by a newer version of s2s")
        if version:
            self._upgrade(version)
        self._current = ModelCatalog({}, {}, [])
        self._limiters: dict[str, ConcurrencyLimiter] = {}
        self._seen = self._data_version()
        if version:
            with self._lock:
                self._current = self._build()

    def _upgrade(self, version: int) -> None:
        for number in range(version + 1, VERSION + 1):
            self._db.execute("BEGIN IMMEDIATE")
            try:
                # Another process, such as a command, may have done it in the meantime.
                if self._db.execute("PRAGMA user_version").fetchone()[0] < number:
                    for statement in UPGRADES[number].split(";"):
                        self._db.execute(statement)
                    self._db.execute(f"PRAGMA user_version={number}")
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    @classmethod
    def create(
        cls, path: str, secrets_key: str, spec: ModelsFile | None, certificates: Certificates | None = None
    ) -> Store:
        """A new database with the content of the models file, if there is one."""
        store = cls(path, secrets_key, certificates)
        with store._change():
            for statement in SCHEMA.split(";"):
                store._db.execute(statement)
            store._db.execute(f"PRAGMA user_version={VERSION}")
            if spec:
                store._import(spec)
        return store

    def close(self) -> None:
        self._db.close()

    def _import(self, spec: ModelsFile) -> None:
        ids: dict[tuple[str, str], str] = {}
        for name, connection in spec.connections.items():
            data = {**connection.model_dump(exclude={"api_key"}), "api_key": connection.api_key.get_secret_value()}
            ids[CONNECTION, name] = self._insert(CONNECTION, name, None, *self._checked(CONNECTION, data))
        for name, model in spec.models.items():
            data = {**model.model_dump(), **{r: ids[CONNECTION, getattr(model, r)] for r in ROLES}}
            ids[MODEL, name] = self._insert(MODEL, name, None, *self._checked(MODEL, data))
        for key in spec.keys:
            models = {"models": [ids[MODEL, m] for m in key.models]}
            self._insert(KEY, key.name, None, models, hash_key(key.key.get_secret_value()))

    # ── The current models ───────────────────────────────────────────

    def _data_version(self) -> int:
        return int(self._db.execute("PRAGMA data_version").fetchone()[0])

    def snapshot(self) -> ModelCatalog:
        """The models as they are now, also after a change by a command in another process."""
        with self._lock:
            seen = self._data_version()  # only counts changes made elsewhere
            if seen != self._seen:
                self._current, self._seen = self._build(), seen
            return self._current

    def _build(self) -> ModelCatalog:
        """Everything in the database, checked. Raises Problem if it doesn't fit together."""
        rows = self._db.execute("SELECT * FROM items ORDER BY rowid").fetchall()
        names = {r["id"]: r["name"] for r in rows}
        blocked = {r[0] for r in self._db.execute("SELECT person FROM blocked")}
        connections: dict[str, Any] = {}
        limiters: dict[str, ConcurrencyLimiter] = {}
        for r in rows:
            if r["kind"] != CONNECTION:
                continue
            connection = _connection.validate_python({**json.loads(r["data"]), "api_key": self._decrypt(r)})
            check_connection(connection)
            old = self._limiters.get(r["id"])
            if old is None or (old.limit, old.wait_s) != (connection.max_concurrent, connection.max_wait_s):
                old = ConcurrencyLimiter(r["name"], connection.max_concurrent, connection.max_wait_s)
            connections[r["name"]], limiters[r["id"]] = connection, old
        models, ids = {}, {}
        for r in rows:
            if r["kind"] != MODEL:
                continue
            data = json.loads(r["data"])
            for role in ROLES:
                if data[role] not in names:
                    raise Problem(role, "That connection doesn't exist.")
                data[role] = names[data[role]]
            model = Model.model_validate(data)
            check_model(model, connections)
            models[r["name"]], ids[r["name"]] = model, r["id"]
        keys = [
            DeviceKey(
                r["name"],
                tuple(names[m] for m in json.loads(r["data"])["models"]),
                r["secret"],
                r["id"],
                r["cert_name"],
            )
            for r in rows
            if r["kind"] == KEY and r["owner"] not in blocked
        ]
        by_name = {names[i]: limiter for i, limiter in limiters.items()}
        revoked = frozenset(r[0] for r in self._db.execute("SELECT serial FROM revoked"))
        catalog = ModelCatalog(connections, models, keys, ids=ids, limiters=by_name, revoked=revoked)
        self._limiters = limiters
        return catalog

    @contextmanager
    def _change(self) -> Iterator[None]:
        """All of a change, or nothing. It's saved only if everything still fits together."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
                after = self._build()
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._current = after

    # ── Secrets ──────────────────────────────────────────────────────

    @staticmethod
    def _cipher_for(secrets_key: str) -> Fernet:
        if len(secrets_key) < MIN_SECRET:
            raise StoreError(f"S2S_SECRETS_KEY must be at least {MIN_SECRET} characters (try: openssl rand -hex 32)")
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"s2s provider keys\0" + secrets_key.encode()).digest()))

    def _decrypt(self, row: sqlite3.Row) -> str:
        if row["secret"] is None:
            return ""
        try:
            return self._cipher.decrypt(row["secret"]).decode()
        except InvalidToken:
            raise StoreError(
                "S2S_SECRETS_KEY isn't the one the saved API keys were encrypted with. Put the old one back, or run "
                "'python -m speech_to_speech.management reset-api-keys' and enter them again"
            ) from None

    @classmethod
    def reset_api_keys(cls, path: str, secrets_key: str) -> list[str]:
        """After S2S_SECRETS_KEY was lost: put a placeholder in place of every saved API key.
        Everything else stays. Returns the names of the connections that need their key again."""
        cipher = cls._cipher_for(secrets_key)
        db = sqlite3.connect(path)
        with db:
            rows = db.execute(
                "SELECT id, name FROM items WHERE kind=? AND secret IS NOT NULL", (CONNECTION,)
            ).fetchall()
            db.executemany(
                "UPDATE items SET secret=?, revision=revision+1 WHERE id=?",
                [(cipher.encrypt(b"enter-the-key-again"), r[0]) for r in rows],
            )
        db.close()
        return [r[1] for r in rows]

    # ── Reading ──────────────────────────────────────────────────────

    @staticmethod
    def _view(r: sqlite3.Row) -> dict[str, Any]:
        item = {
            "id": r["id"],
            "revision": r["revision"],
            "name": r["name"],
            "owner": r["owner"],
            **json.loads(r["data"]),
        }
        if r["kind"] == CONNECTION:
            item["has_api_key"] = r["secret"] is not None
        if r["kind"] == KEY:
            item["last_used"] = r["last_used"]
            item["certificate"] = (
                {"name": r["cert_name"], "serial": r["cert_serial"], "since": r["cert_since"]}
                if r["cert_name"]
                else None
            )
        return item

    def _rows(self, kind: str) -> list[sqlite3.Row]:
        return self._db.execute("SELECT * FROM items WHERE kind=? ORDER BY name COLLATE NOCASE", (kind,)).fetchall()

    def _row(self, kind: str, item_id: str) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM items WHERE kind=? AND id=?", (kind, item_id)).fetchone()
        if row is None:
            raise NotFound
        found: sqlite3.Row = row
        return found

    def listing(self, kind: str) -> list[dict[str, Any]]:
        with self._lock:
            return [self._view(r) for r in self._rows(kind)]

    def get(self, kind: str, item_id: str) -> dict[str, Any]:
        with self._lock:
            return self._view(self._row(kind, item_id))

    def for_test(self, connection_id: str) -> tuple[Any, str | None]:
        """The connection with its API key, and the voice of a model that uses it."""
        with self._lock:
            row = self._row(CONNECTION, connection_id)
            connection = _connection.validate_python({**json.loads(row["data"]), "api_key": self._decrypt(row)})
            users = self._users_of(CONNECTION, connection_id)
            return connection, json.loads(users[0]["data"])["voice"] if users else None

    # ── Changing ─────────────────────────────────────────────────────

    def _checked(self, kind: str, fields: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
        """The settings with their defaults filled in, and the encrypted API key."""
        try:
            if kind == CONNECTION:
                fields = {**fields, "api_key": fields.get("api_key") or ""}
                connection = _connection.validate_python(fields)
                check_connection(connection)
                api_key = connection.api_key.get_secret_value()
                secret = self._cipher.encrypt(api_key.encode()) if api_key else None
                return connection.model_dump(exclude={"api_key"}), secret
            if kind == MODEL:
                return Model.model_validate(fields).model_dump(), None
        except ValidationError as exc:
            raise _problem(exc) from None
        if extra := set(fields) - {"models"}:
            raise Problem(sorted(extra)[0], NO_SUCH_SETTING)
        models = fields.get("models")
        known = {r["id"] for r in self._rows(MODEL)}
        if not isinstance(models, list) or not models or not all(isinstance(m, str) for m in models):
            raise Problem("models", "Choose at least one model.")
        if not known.issuperset(models):
            raise Problem("models", "One of those models doesn't exist.")
        return {"models": list(dict.fromkeys(models))}, None

    @staticmethod
    def _name(kind: str, name: Any) -> str:
        if kind == KEY:
            name = " ".join(name.split()) if isinstance(name, str) else ""
            if not name or len(name) > 64 or not name.isprintable():
                raise Problem("name", "Give it a name of up to 64 characters.")
        elif not isinstance(name, str) or not SIMPLE_NAME.fullmatch(name):
            raise Problem("name", "Use up to 64 letters, digits, dots, dashes and underscores for the name.")
        return str(name)

    @staticmethod
    def _owner(owner: Any) -> str | None:
        if owner is None or (isinstance(owner, str) and PERSON.fullmatch(owner)):
            return owner
        raise Problem("owner", "That isn't a person's ID.")

    def _insert(self, kind: str, name: str, owner: str | None, data: dict[str, Any], secret: bytes | None) -> str:
        item_id = f"{kind[0]}_{secrets.token_hex(8)}"
        self._db.execute(
            "INSERT INTO items (id,kind,name,owner,data,secret) VALUES (?,?,?,?,?,?)",
            (item_id, kind, name, owner, json.dumps(data), secret),
        )
        return item_id

    def _name_is_free(self, kind: str, name: str, item_id: str = "") -> None:
        taken = self._db.execute(
            "SELECT id FROM items WHERE kind=? AND name=? AND id<>?", (kind, name, item_id)
        ).fetchone()
        if taken:
            raise Conflict("name_taken", f"There already is one named {name}.", [taken[0]])

    def _certificates_are_set_up(self, kind: str, data: dict[str, Any]) -> None:
        if kind == MODEL and data["certificates"] != "off" and self.certificates is None:
            raise Problem("certificates", "Certificates aren't set up on s2s yet. See docs/CERTIFICATES.md.")

    def add(self, kind: str, fields: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """Returns the new item, and for a device key the key itself, which can't be read again."""
        fields = dict(fields)
        name, owner = self._name(kind, fields.pop("name", None)), self._owner(fields.pop("owner", None))
        token = secrets.token_urlsafe(32) if kind == KEY else None
        with self._change():
            self._name_is_free(kind, name)
            data, secret = self._checked(kind, fields)
            self._certificates_are_set_up(kind, data)
            item_id = self._insert(kind, name, owner, data, hash_key(token) if token else secret)
        return self.get(kind, item_id), token

    def change(self, kind: str, item_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        fields = dict(fields)
        revision = fields.pop("revision", None)
        if not isinstance(revision, int):
            raise Problem("revision", "Send the revision you read.")
        with self._change():
            row = self._row(kind, item_id)
            if row["revision"] != revision:
                raise Conflict("changed", "Someone else changed this in the meantime.", [item_id])
            name = self._name(kind, fields.pop("name", row["name"]))
            owner = self._owner(fields.pop("owner", row["owner"]))
            self._name_is_free(kind, name, item_id)
            before = json.loads(row["data"])
            if kind == CONNECTION:
                if fields.get("type", before["type"]) != before["type"]:
                    raise Problem("type", "The type can't be changed. Add a new connection instead.")
                if fields.get("url", before["url"]) != before["url"] and row["secret"] and "api_key" not in fields:
                    # Otherwise the saved key could be sent to anyone's server.
                    raise Problem("api_key", "Enter the API key again, because the address changed.")
                fields.setdefault("api_key", self._decrypt(row))
            data, secret = self._checked(kind, {**before, **fields})
            if data.get("certificates") != before.get("certificates"):
                self._certificates_are_set_up(kind, data)
            self._db.execute(
                "UPDATE items SET name=?, owner=?, data=?, secret=?, revision=revision+1 WHERE id=?",
                (name, owner, json.dumps(data), row["secret"] if kind == KEY else secret, item_id),
            )
        return self.get(kind, item_id)

    def replace_key(self, item_id: str) -> tuple[dict[str, Any], str]:
        token = secrets.token_urlsafe(32)
        with self._change():
            self._row(KEY, item_id)
            self._db.execute(
                "UPDATE items SET secret=?, revision=revision+1, last_used=NULL WHERE id=?", (hash_key(token), item_id)
            )
        return self.get(KEY, item_id), token

    def _users_of(self, kind: str, item_id: str) -> list[sqlite3.Row]:
        """The models that use a connection, or the keys that list a model."""
        if kind == CONNECTION:
            return [r for r in self._rows(MODEL) if item_id in [json.loads(r["data"])[role] for role in ROLES]]
        return [r for r in self._rows(KEY) if item_id in json.loads(r["data"])["models"]] if kind == MODEL else []

    def remove(self, kind: str, item_id: str) -> str:
        """Returns the name it had."""
        with self._change():
            row = self._row(kind, item_id)
            if users := self._users_of(kind, item_id):
                raise Conflict("in_use", f"Used by {_and([u['name'] for u in users])}.", [u["id"] for u in users])
            self._db.execute("DELETE FROM items WHERE id=?", (item_id,))
        return str(row["name"])

    def key_used(self, key_id: str) -> None:
        with self._lock:
            self._db.execute("UPDATE items SET last_used=? WHERE id=?", (now(), key_id))

    # ── Certificates ─────────────────────────────────────────────────

    def _may_use(self, row: sqlite3.Row, shown: Shown | None) -> None:
        if shown and self._db.execute("SELECT 1 FROM revoked WHERE serial=?", (shown.serial,)).fetchone():
            raise Refused("certificate_revoked")
        if row["cert_name"] and shown is None:
            raise Refused("certificate_required")
        if row["cert_name"] and shown and shown.name != row["cert_name"]:
            raise Refused("certificate_mismatch")

    def use_certificate(self, key_id: str, shown: Shown | None, required: bool) -> bool:
        """Whether a device with this key proved itself with its certificate, too.

        The first certificate ties the key to its name. From then on the key alone isn't enough, or a
        stolen key would do. Raises Refused if the device may not go on."""
        with self._lock:
            row = self._row(KEY, key_id)
            self._may_use(row, shown)
            if shown is None:
                if required:
                    raise Refused("certificate_required")
                return False
            if row["cert_name"]:
                self._db.execute("UPDATE items SET cert_serial=? WHERE id=?", (shown.serial, key_id))
                return True
            with self._change():
                self._db.execute(
                    "UPDATE items SET cert_name=?, cert_serial=?, cert_since=? WHERE id=?",
                    (shown.name, shown.serial, now(), key_id),
                )
            logger.info("%s is now tied to the certificate %s", row["name"], shown.name)
            return True

    def certificate_name(self, key_id: str, shown: Shown | None) -> str:
        """The name for a new certificate for this key's device. Raises Refused if it can't have one."""
        with self._lock:
            row = self._row(KEY, key_id)
            self._may_use(row, shown)
            wanted = any(
                json.loads(self._row(MODEL, m)["data"])["certificates"] != "off"
                for m in json.loads(row["data"])["models"]
            )
            if not wanted or (row["cert_name"] and row["cert_name"] != key_id):
                raise Refused("certificate_not_needed")  # it doesn't use one, or uses another CA client's
            return key_id

    def reset_certificate(self, key_id: str) -> str:
        """Lets the device in with its key once more. Returns the key's name."""
        with self._change():
            row = self._row(KEY, key_id)
            self._db.execute("UPDATE items SET cert_name=NULL, cert_serial=NULL, cert_since=NULL WHERE id=?", (key_id,))
        return str(row["name"])

    def revoke_certificates(self, serials: set[str]) -> None:
        """The CA revoked these. They stay refused, also while the CA can't be reached."""
        with self._lock:
            new = serials - {r[0] for r in self._db.execute("SELECT serial FROM revoked")}
            if not new:
                return
            with self._change():
                self._db.executemany("INSERT INTO revoked VALUES (?)", [(s,) for s in new])
            for row in self._rows(KEY):
                if row["cert_serial"] in new:
                    logger.warning("The CA revoked the certificate of %s (%s)", row["name"], row["id"])

    # ── People ───────────────────────────────────────────────────────

    def block(self, person: str, blocked: bool) -> None:
        with self._change():
            self._db.execute(
                "INSERT OR IGNORE INTO blocked VALUES (?)" if blocked else "DELETE FROM blocked WHERE person=?",
                (person,),
            )

    def delete_person(self, person: str) -> None:
        """Deletes everything they own, unless that would break something of someone else's."""
        with self._change():
            owned = self._db.execute("SELECT * FROM items WHERE owner=?", (person,)).fetchall()
            users = {
                u["id"]: u["name"] for r in owned for u in self._users_of(r["kind"], r["id"]) if u["owner"] != person
            }
            if users:
                raise Conflict("in_use", f"Something they own is used by {_and(list(users.values()))}.", list(users))
            self._db.execute("DELETE FROM items WHERE owner=?", (person,))
            self._db.execute("DELETE FROM blocked WHERE person=?", (person,))
