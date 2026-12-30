# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").

"""Speaker store behind a pluggable interface.

``SpeakerStore`` is the contract; ``SqliteNumpyStore`` is the v1 implementation —
embeddings as BLOBs in SQLite, mirrored into an in-memory (N, D) matrix so a
query is one normalized matrix-vector product (sub-ms for N < ~thousands).

Limits (documented): SQLite is single-writer (one enroll/delete at a time; reads
concurrent). Fine for a single-instance, read-heavy, occasional-enrollment
service. Horizontal scale / high write rate → swap in QdrantStore/ChromaStore
behind this same interface (collection per embedding_model).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

logger = logging.getLogger("speaker_id.store")


@dataclass
class Match:
    speaker_id: str
    name: Optional[str]
    score: float
    blocked: bool = False


@dataclass
class SpeakerMeta:
    speaker_id: str
    name: Optional[str]
    language: Optional[str]
    samples: int
    created: str
    owner: Optional[str] = None  # a person's ID in the enCadence console; None = the household
    revision: int = 1  # goes up with each change to the name, language or owner
    blocked: bool = False  # because the owner is: never recognized
    consent_ts: Optional[str] = None
    consent_by: Optional[str] = None


@dataclass
class Invite:
    id: str
    speaker_id: str
    email: Optional[str]
    created: str
    expires: str
    revoked: bool
    samples_added: int
    last_used: Optional[str]


class SpeakerStore(Protocol):
    def add_speaker(self, name: Optional[str], language: Optional[str], speaker_id: Optional[str] = None) -> str: ...
    def add_embedding(self, speaker_id: str, embedding: np.ndarray, sample_source: str = "") -> str: ...
    def query(self, embedding: np.ndarray, top_k: int = 5) -> list[Match]: ...
    def list_speakers(self) -> list[SpeakerMeta]: ...
    def delete_speaker(self, speaker_id: str) -> bool: ...
    def count(self) -> int: ...


class SqliteNumpyStore:
    def __init__(self, path: str, dim: int, embedding_model: str) -> None:
        self.dim = dim
        self.embedding_model = embedding_model
        # For every use of the connection, reads too: all threads share it.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA secure_delete=ON")  # overwrite deleted voiceprints
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                speaker_id TEXT PRIMARY KEY,
                name       TEXT,
                language   TEXT,
                created    TEXT,
                consent    INTEGER DEFAULT 0,
                consent_ts TEXT,
                consent_by TEXT,
                owner      TEXT,
                revision   INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS blocked (person TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS embeddings (
                id              TEXT PRIMARY KEY,
                speaker_id      TEXT NOT NULL REFERENCES speakers(speaker_id) ON DELETE CASCADE,
                vec             BLOB NOT NULL,
                dim             INTEGER NOT NULL,
                embedding_model TEXT NOT NULL,
                sample_source   TEXT,
                date            TEXT
            );
            CREATE TABLE IF NOT EXISTS invites (
                id            TEXT PRIMARY KEY,
                speaker_id    TEXT NOT NULL REFERENCES speakers(speaker_id) ON DELETE CASCADE,
                email         TEXT,
                token_hash    TEXT NOT NULL UNIQUE,
                created       TEXT,
                expires       TEXT,
                revoked       INTEGER DEFAULT 0,
                samples_added INTEGER DEFAULT 0,
                last_used     TEXT
            );
            """
        )
        self._conn.commit()
        self._migrate()
        # in-memory mirror: speaker_id list + parallel (N, dim) matrix. Always replaced
        # together, so a query during a change can't pair a score with the wrong person.
        self._bank: tuple[list[str], np.ndarray] = ([], np.zeros((0, dim), dtype=np.float32))
        self._reload()

    def _migrate(self) -> None:
        """Add columns introduced after a DB was first created (CREATE TABLE IF
        NOT EXISTS won't alter an existing table) so a Phase-1 store keeps its data."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(speakers)").fetchall()}
        for col, ddl in (("consent", "INTEGER DEFAULT 0"), ("consent_ts", "TEXT"), ("consent_by", "TEXT"),
                         ("owner", "TEXT"), ("revision", "INTEGER NOT NULL DEFAULT 1")):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE speakers ADD COLUMN {col} {ddl}")
        self._conn.commit()

    # ── matrix mirror ────────────────────────────────────────────────────
    def _reload(self) -> None:
        rows = self._conn.execute(
            "SELECT speaker_id, vec FROM embeddings WHERE embedding_model=? AND dim=?",
            (self.embedding_model, self.dim),
        ).fetchall()
        if rows:
            mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]).astype(np.float32)
        else:
            mat = np.zeros((0, self.dim), dtype=np.float32)
        self._bank = ([r[0] for r in rows], mat)
        logger.info("store: loaded %d embeddings for model %s", len(rows), self.embedding_model)

    # ── writes ───────────────────────────────────────────────────────────
    def add_speaker(
        self,
        name: Optional[str],
        language: Optional[str],
        speaker_id: Optional[str] = None,
        consent: bool = False,
        owner: Optional[str] = None,
        consent_by: Optional[str] = None,
    ) -> str:
        sid = speaker_id or f"u_{uuid.uuid4().hex[:12]}"
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO speakers(speaker_id, name, language, created, consent, consent_ts, owner, consent_by)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (sid, name, language, now, 1 if consent else 0, now if consent else None, owner, consent_by),
            )
            self._conn.commit()
        return sid

    def add_embedding(self, speaker_id: str, embedding: np.ndarray, sample_source: str = "") -> str:
        v = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        if v.shape[0] != self.dim:
            raise ValueError(f"embedding dim {v.shape[0]} != store dim {self.dim}")
        eid = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO embeddings(id, speaker_id, vec, dim, embedding_model, sample_source, date)"
                " VALUES (?,?,?,?,?,?,?)",
                (eid, speaker_id, v.tobytes(), self.dim, self.embedding_model, sample_source,
                 time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
            )
            self._conn.commit()
            self._reload()
        return eid

    def _delete(self, speaker_ids: list[str]) -> int:
        """Voiceprints are gone from the file too, not just marked as free space. Needs the lock."""
        found = 0
        for sid in speaker_ids:
            self._conn.execute("DELETE FROM embeddings WHERE speaker_id=?", (sid,))
            self._conn.execute("DELETE FROM invites WHERE speaker_id=?", (sid,))
            found += self._conn.execute("DELETE FROM speakers WHERE speaker_id=?", (sid,)).rowcount
        self._conn.commit()
        self._reload()
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        return found

    def delete_speaker(self, speaker_id: str) -> bool:
        with self._lock:
            return self._delete([speaker_id]) > 0

    def update_speaker(self, speaker_id: str, revision: int, name: Optional[str], language: Optional[str],
                       owner: Optional[str]) -> bool:
        """False if it's gone, or no longer at that revision."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE speakers SET name=?, language=?, owner=?, revision=revision+1 WHERE speaker_id=? AND revision=?",
                (name, language, owner, speaker_id, revision))
            self._conn.commit()
            return cur.rowcount > 0

    # ── people (the enCadence console knows who they are) ────────────────
    def block(self, person: str, blocked: bool) -> None:
        """Their voices stay in the comparison, so nobody else is taken for them, but come out as unknown."""
        with self._lock:
            self._conn.execute("INSERT OR IGNORE INTO blocked VALUES (?)" if blocked else
                               "DELETE FROM blocked WHERE person=?", (person,))
            self._conn.commit()

    def delete_person(self, person: str) -> list[str]:
        """Deletes every voice they own; returns the IDs."""
        with self._lock:
            ids = [r[0] for r in self._conn.execute("SELECT speaker_id FROM speakers WHERE owner=?", (person,))]
            self._conn.execute("DELETE FROM blocked WHERE person=?", (person,))
            self._delete(ids)
            return ids

    def set_consent(self, speaker_id: str, consent: bool = True) -> bool:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            cur = self._conn.execute(
                "UPDATE speakers SET consent=?, consent_ts=? WHERE speaker_id=?",
                (1 if consent else 0, now if consent else None, speaker_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── invites (Phase 5B: scoped self-enrollment) ───────────────────────
    def add_invite(self, speaker_id: str, email: Optional[str], token_hash: str, expires: str) -> str:
        iid = f"inv_{uuid.uuid4().hex[:12]}"
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            self._conn.execute(
                "INSERT INTO invites(id, speaker_id, email, token_hash, created, expires, revoked, samples_added)"
                " VALUES (?,?,?,?,?,?,0,0)",
                (iid, speaker_id, email, token_hash, now, expires),
            )
            self._conn.commit()
        return iid

    def get_invite_by_token_hash(self, token_hash: str) -> Optional[tuple[Invite, str]]:
        """Return (Invite, speaker_name) for a token hash, or None. Read-only — the
        caller checks expiry/revocation so it can distinguish 'gone' from 'unknown'."""
        with self._lock:
            r = self._conn.execute(
                "SELECT i.id, i.speaker_id, i.email, i.created, i.expires, i.revoked, i.samples_added,"
                " i.last_used, s.name FROM invites i JOIN speakers s ON s.speaker_id=i.speaker_id"
                " WHERE i.token_hash=?", (token_hash,),
            ).fetchone()
        if not r:
            return None
        return Invite(id=r[0], speaker_id=r[1], email=r[2], created=r[3], expires=r[4],
                      revoked=bool(r[5]), samples_added=r[6], last_used=r[7]), r[8]

    def touch_invite(self, invite_id: str) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            self._conn.execute(
                "UPDATE invites SET samples_added=samples_added+1, last_used=? WHERE id=?", (now, invite_id))
            self._conn.commit()

    def revoke_invite(self, invite_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE invites SET revoked=1 WHERE id=?", (invite_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_invites(self) -> list[tuple[Invite, Optional[str]]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT i.id, i.speaker_id, i.email, i.created, i.expires, i.revoked, i.samples_added,"
                " i.last_used, s.name FROM invites i JOIN speakers s ON s.speaker_id=i.speaker_id"
                " ORDER BY i.created DESC"
            ).fetchall()
        return [(Invite(id=r[0], speaker_id=r[1], email=r[2], created=r[3], expires=r[4],
                        revoked=bool(r[5]), samples_added=r[6], last_used=r[7]), r[8]) for r in rows]

    # ── reads ────────────────────────────────────────────────────────────
    def query(self, embedding: np.ndarray, top_k: int = 5) -> list[Match]:
        ids, mat = self._bank
        if not ids:
            return []
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        sims = mat @ q  # both L2-normalized → cosine
        # aggregate per speaker by max similarity across that speaker's samples
        best: dict[str, float] = {}
        for sid, s in zip(ids, sims):
            if s > best.get(sid, -1.0):
                best[sid] = float(s)
        about = self._names()
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [Match(sid, about[sid][0], score, about[sid][1]) for sid, score in ranked if sid in about]

    def score_against_speaker(self, embedding: np.ndarray, speaker_id: str) -> float:
        """Max cosine of an embedding against ONE speaker's samples (0 if none).

        Lets the scoped invite test-my-voice report a self-match score without
        querying — or leaking — any other enrolled speaker.
        """
        ids, mat = self._bank
        if not ids:
            return 0.0
        q = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        sims = mat @ q
        vals = [float(s) for sid, s in zip(ids, sims) if sid == speaker_id]
        return max(vals) if vals else 0.0

    def list_speakers(self) -> list[SpeakerMeta]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.speaker_id, s.name, s.language, s.created,"
                # Only samples the current model can match; others need re-enrollment.
                " (SELECT COUNT(*) FROM embeddings e WHERE e.speaker_id=s.speaker_id"
                " AND e.embedding_model=? AND e.dim=?),"
                " s.owner, s.revision, s.owner IN (SELECT person FROM blocked), s.consent, s.consent_ts, s.consent_by "
                "FROM speakers s ORDER BY s.created",
                (self.embedding_model, self.dim),
            ).fetchall()
        return [SpeakerMeta(speaker_id=r[0], name=r[1], language=r[2], created=r[3], samples=r[4], owner=r[5],
                            revision=r[6], blocked=bool(r[7]), consent_ts=r[9] if r[8] else None,
                            consent_by=r[10] if r[8] else None) for r in rows]

    def speaker(self, speaker_id: str) -> Optional[SpeakerMeta]:
        return next((s for s in self.list_speakers() if s.speaker_id == speaker_id), None)

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0]

    def consent_status(self, speaker_id: str) -> bool:
        with self._lock:
            r = self._conn.execute("SELECT consent FROM speakers WHERE speaker_id=?", (speaker_id,)).fetchone()
        return bool(r[0]) if r else False

    def _names(self) -> dict[str, tuple[Optional[str], bool]]:
        """Name, and whether they're blocked."""
        with self._lock:
            return {r[0]: (r[1], bool(r[2])) for r in self._conn.execute(
                "SELECT speaker_id, name, owner IN (SELECT person FROM blocked) FROM speakers").fetchall()}
