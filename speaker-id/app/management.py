# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").

"""The management API, on its own internal port. The enCadence console uses it.

It trusts the console: whoever has MANAGEMENT_API_KEY can do everything here.
docs/SPEAKER_ID.md describes it; docs/MANAGEMENT.md has the rules shared with s2s.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
import re
import secrets
import socket
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import mailer, recordings

logger = logging.getLogger("speaker_id.management")

BASE = "/manage/v1"
MIN_KEY = 32
PERSON = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
LANGUAGE = re.compile(r"[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*")
EMAIL = re.compile(r"[^\s@<>,;]+@[^\s@<>,;]+")
MAX_NAME = 64
MAX_AUDIO = 25 * 1024 * 1024

Fields = dict[str, Any]


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str, field: Optional[str] = None, items: Any = ()) -> None:
        self.answer = JSONResponse(
            {"error": {"code": code, "message": message, "field": field, "items": list(items)}}, status)


def invalid(field: Optional[str], message: str) -> Problem:
    return Problem(400, "invalid", message, field)


def gone() -> Problem:
    return Problem(404, "not_found", "That doesn't exist, or was removed.")


class _RequireKey:
    """Refuses everything but /health without the key, before reading what was sent."""

    def __init__(self, app: Any, key: str) -> None:
        self.app, self.key = app, key.encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] != f"{BASE}/health":
            headers = dict(scope["headers"])
            scheme, _, given = headers.get(b"authorization", b"").partition(b" ")
            person = headers.get(b"acting-person", b"").decode("latin-1")
            problem = None
            if scheme.lower() != b"bearer" or not hmac.compare_digest(given.strip(), self.key):
                logger.warning("refused %s %s: wrong or missing key", scope["method"], scope["path"])
                problem = Problem(401, "unauthorized", "Wrong or missing management key.")
            elif not PERSON.fullmatch(person):
                problem = invalid("Acting-Person", "Say who is asking, in the Acting-Person header.")
            if problem:
                await problem.answer(scope, receive, send)
                return
            scope = {**scope, "state": {**scope.get("state", {}), "person": person}}
        await self.app(scope, receive, send)


def _only(fields: Fields, *known: str) -> Fields:
    """An unknown field is a mistake, not something to ignore."""
    for field in fields:
        if field not in known:
            raise invalid(field, "There's no such setting, or it can't be changed.")
    return fields


def _name(value: Any) -> str:
    # The LLM is told this name, so it must stay on one line.
    name = " ".join(value.split()) if isinstance(value, str) else ""
    if not name or len(name) > MAX_NAME or not name.isprintable():
        raise invalid("name", f"Give a name of up to {MAX_NAME} characters.")
    return name


def _language(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, str) and LANGUAGE.fullmatch(value)):
        return value
    raise invalid("language", "Send a language code such as en, or null.")


def _owner(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, str) and PERSON.fullmatch(value)):
        return value
    raise invalid("owner", "That isn't a person's ID.")


def create_management_app(service: Any, key: str) -> FastAPI:
    """`service` is app.main, which holds the models and does the recognizing."""
    app = FastAPI(openapi_url=None)
    app.add_middleware(_RequireKey, key=key)
    store = service._state["store"]

    @app.exception_handler(Problem)
    async def on_problem(_: Request, e: Problem) -> JSONResponse:
        return e.answer

    @app.exception_handler(StarletteHTTPException)
    async def on_http(_: Request, e: StarletteHTTPException) -> JSONResponse:
        return (gone() if e.status_code == 404 else Problem(e.status_code, "invalid", str(e.detail))).answer

    @app.exception_handler(RequestValidationError)
    async def on_body(_: Request, e: RequestValidationError) -> JSONResponse:
        if any("file" in error["loc"] for error in e.errors()):
            return invalid("file", "Send the recording as a file.").answer
        return invalid(None, "Send a JSON object.").answer

    def note(request: Request, what: str, *args: Any) -> None:
        logger.info("%s " + what, request.state.person, *args)

    def view(s: Any) -> Fields:
        return {
            "id": s.speaker_id, "revision": s.revision, "name": s.name, "language": s.language, "owner": s.owner,
            "blocked": s.blocked, "samples": s.samples, "created": s.created,
            "consent": {"given_by": s.consent_by, "at": s.consent_ts} if s.consent_ts else None,
        }

    def the_voice(voice_id: str) -> Any:
        found = store.speaker(voice_id)
        if found is None:
            raise gone()
        return found

    def free_name(name: str, voice_id: Optional[str] = None) -> str:
        """s2s can limit a model to certain names, ignoring case, so two voices can't share one."""
        taken = [s.speaker_id for s in store.list_speakers()
                 if (s.name or "").casefold() == name.casefold() and s.speaker_id != voice_id]
        if taken:
            raise Problem(409, "name_taken", f"There already is a voice named {name}.", items=taken)
        return name

    async def audio(file: UploadFile) -> bytes:
        data = await file.read(MAX_AUDIO + 1)
        if len(data) > MAX_AUDIO:
            raise invalid("file", "That recording is too large.")
        return data

    # ── This service ─────────────────────────────────────────────────

    @app.get(BASE + "/health")
    async def health() -> Fields:
        return {"ok": True}

    @app.get(BASE + "/about")
    async def about() -> Fields:
        return {"part": "speaker-id", "version": service.VERSION, "supports": ["voices", "invites", "people"]}

    @app.get(BASE + "/status")
    async def status() -> Fields:
        embedder, voices = service._state["embedder"], store.list_speakers()
        empty = [s.name or s.speaker_id for s in voices if not s.samples]
        checks = [
            {"name": "Voice model", "ok": True, "detail": f"{embedder.model_id} on {embedder.device}"},
            {"name": "Voices", "ok": not empty,
             "detail": f"No usable recordings yet: {', '.join(empty)}" if empty else f"{len(voices)} ready"},
        ]
        if recordings.SAVE_AUDIO_DIR:
            checks.append({"name": "Recordings", "ok": True, "detail": "What people say is being kept, for testing"})
        return {"ok": all(c["ok"] for c in checks), "checks": checks}

    # ── Voices ───────────────────────────────────────────────────────

    @app.get(BASE + "/voices")
    async def voices() -> Fields:
        return {"items": [view(s) for s in store.list_speakers()]}

    @app.post(BASE + "/voices", status_code=201)
    async def add_voice(request: Request, fields: Fields = Body()) -> Fields:
        _only(fields, "name", "language", "owner", "consent")
        name, language, owner = _name(fields.get("name")), _language(fields.get("language")), _owner(fields.get("owner"))
        consent = fields.get("consent")
        given_by = consent.get("given_by") if isinstance(consent, dict) and set(consent) == {"given_by"} else None
        if not (isinstance(given_by, str) and PERSON.fullmatch(given_by)):
            raise invalid("consent", "A voiceprint is biometric data. Say who gave consent, as given_by.")
        voice = store.add_speaker(free_name(name), language, consent=True, owner=owner, consent_by=given_by)
        note(request, "added the voice %s (%s), with the consent of %s", name, voice, given_by)
        return view(the_voice(voice))

    @app.post(BASE + "/voices/test")
    async def test_voice(file: UploadFile = File()) -> Fields:
        data = await audio(file)
        try:
            speech = service.trim_speech(service.decode_to_f32_16k(data))
            embedding = service._state["embedder"].embed(speech)
        except Exception as e:
            raise invalid("file", f"That recording can't be used: {e}") from None
        v = service.decide(store.query(embedding), service.SIMILARITY_THRESHOLD, service.AMBIGUOUS_MARGIN)
        return {"decision": v.decision, "voice": v.speaker_id, "name": v.name, "score": round(v.score, 4),
                "threshold": service.SIMILARITY_THRESHOLD}

    @app.get(BASE + "/voices/{voice_id}")
    async def voice(voice_id: str) -> Fields:
        return view(the_voice(voice_id))

    @app.patch(BASE + "/voices/{voice_id}")
    async def change_voice(request: Request, voice_id: str, fields: Fields = Body()) -> Fields:
        _only(fields, "revision", "name", "language", "owner")
        now, revision = the_voice(voice_id), fields.get("revision")
        if type(revision) is not int:
            raise invalid("revision", "Send the revision you read.")
        name = free_name(_name(fields["name"]), voice_id) if "name" in fields else now.name
        language = _language(fields["language"]) if "language" in fields else now.language
        owner = _owner(fields["owner"]) if "owner" in fields else now.owner
        if not store.update_speaker(voice_id, revision, name, language, owner):
            the_voice(voice_id)
            raise Problem(409, "changed", "Someone changed this in the meantime. Look at it again first.")
        note(request, "changed the voice %s (%s): %s", name, voice_id, ", ".join(sorted(set(fields) - {"revision"})))
        return view(the_voice(voice_id))

    @app.delete(BASE + "/voices/{voice_id}")
    async def delete_voice(request: Request, voice_id: str) -> Fields:
        name = the_voice(voice_id).name
        store.delete_speaker(voice_id)
        count = recordings.forget(voice_id)
        note(request, "deleted the voice %s (%s) and %d recordings", name, voice_id, count)
        return {"ok": True}

    @app.post(BASE + "/voices/{voice_id}/samples", status_code=201)
    async def add_sample(request: Request, voice_id: str, file: UploadFile = File()) -> Fields:
        if not the_voice(voice_id).consent_ts:
            raise invalid("consent", "This person hasn't given consent yet. They can do that through their invitation.")
        data = await audio(file)
        try:
            added = service.enroll(voice_id, data, source=f"console:{request.state.person}")
        except HTTPException as e:
            raise (gone() if e.status_code == 404 else invalid("file", str(e.detail))) from None
        note(request, "added a recording to %s", voice_id)
        return {"id": added.sample_id, "samples": added.samples, "seconds": added.duration_s}

    # ── Invitations: people consent and record on their own page ─────

    def active_invites() -> list[Any]:
        return [(i, name) for i, name in store.list_invites() if service._invite_status(i) == "active"]

    def invite_view(i: Any, name: Optional[str]) -> Fields:
        return {"id": i.id, "voice": i.speaker_id, "name": name, "email": i.email, "created": i.created,
                "expires_at": i.expires, "samples_added": i.samples_added, "last_used": i.last_used}

    @app.get(BASE + "/invites")
    async def invites() -> Fields:
        return {"items": [invite_view(*found) for found in active_invites()]}

    @app.post(BASE + "/invites", status_code=201)
    def add_invite(request: Request, fields: Fields = Body()) -> Fields:  # not async: sending mail takes time
        _only(fields, "voice", "name", "owner", "email")
        if not service.PUBLIC_BASE_URL:
            raise invalid(None, "Set PUBLIC_BASE_URL on speaker-id first: it's where the invitation leads.")
        email, voice_id = fields.get("email"), fields.get("voice")
        if email is not None and not (isinstance(email, str) and EMAIL.fullmatch(email)):
            raise invalid("email", "That isn't an email address.")
        if voice_id is None:
            name, owner = free_name(_name(fields.get("name"))), _owner(fields.get("owner"))
            voice_id = store.add_speaker(name, None, consent=False, owner=owner)
        elif "name" in fields or "owner" in fields:
            raise invalid("voice", "Send either an existing voice, or a name for a new one.")
        else:
            name = the_voice(str(voice_id)).name
        token = secrets.token_urlsafe(32)
        expires = datetime.now(timezone.utc) + timedelta(hours=service.INVITE_TTL_HOURS)
        invite_id = store.add_invite(voice_id, email, service._token_hash(token), expires.strftime("%Y-%m-%dT%H:%M:%SZ"))
        link = f"{service.PUBLIC_BASE_URL}/enroll/invite?token={token}"
        # Without a mail server the mailer writes the link to the log. The console shows it instead.
        sent = bool(email and mailer.SMTP_HOST) and mailer.send_invite_email(email, link, service.INVITE_TTL_HOURS, name)
        note(request, "invited %s (%s), %s", name, voice_id, "by email" if sent else "not by email")
        made = next(found for found in store.list_invites() if found[0].id == invite_id)
        return {**invite_view(*made), "link": link, "email_sent": sent}

    @app.delete(BASE + "/invites/{invite_id}")
    async def cancel_invite(request: Request, invite_id: str) -> Fields:
        if invite_id not in [i.id for i, _ in active_invites()]:
            raise gone()
        store.revoke_invite(invite_id)
        note(request, "cancelled the invitation %s", invite_id)
        return {"ok": True}

    # ── People ───────────────────────────────────────────────────────

    def person_id(person: str) -> str:
        if not PERSON.fullmatch(person):
            raise invalid(None, "That isn't a person's ID.")
        return person

    @app.put(BASE + "/people/{person}")
    async def set_person(request: Request, person: str, fields: Fields = Body()) -> Fields:
        blocked = _only(fields, "blocked").get("blocked")
        if not isinstance(blocked, bool):
            raise invalid("blocked", "Send true or false.")
        store.block(person_id(person), blocked)
        note(request, "%s the person %s", "blocked" if blocked else "unblocked", person)
        return {"ok": True}

    @app.delete(BASE + "/people/{person}")
    async def delete_person(request: Request, person: str) -> Fields:
        count = sum(recordings.forget(voice_id) for voice_id in store.delete_person(person_id(person)))
        note(request, "deleted what the person %s owned, and %d recordings", person, count)
        return {"ok": True}

    return app


class _Server(uvicorn.Server):
    """The main server handles the signals."""

    @contextlib.contextmanager
    def capture_signals(self):  # type: ignore[no-untyped-def]
        yield


@contextlib.asynccontextmanager
async def running(on: bool, service: Any):  # type: ignore[no-untyped-def]
    """Keeps the port open while the service runs; yields its address, or None if it's off."""
    if not on:
        yield None
        return
    key = os.environ.get("MANAGEMENT_API_KEY", "").strip()
    if len(key) < MIN_KEY:
        raise RuntimeError(f"UNIFIED_SYSTEM_ACCESS needs MANAGEMENT_API_KEY, at least {MIN_KEY} characters "
                           "(try: openssl rand -hex 32)")
    host, port = os.environ.get("MANAGEMENT_LISTEN_HOST") or "127.0.0.1", os.environ.get("MANAGEMENT_PORT") or "9101"
    try:
        listener = socket.create_server((host, int(port)))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"The management port {host}:{port} can't be opened: {e}") from None
    server = _Server(uvicorn.Config(create_management_app(service, key), log_level="warning", access_log=False))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    address = listener.getsockname()[:2]
    logger.info("management API on http://%s:%d%s", *address, BASE)
    try:
        yield address
    finally:
        server.should_exit = True
        await task
