# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""The management API, on its own internal port. The enCadence console uses it.

It trusts the console: whoever has MANAGEMENT_API_KEY can do everything here. The rules shared
with the other parts are in docs/MANAGEMENT.md.
"""

from __future__ import annotations

import hmac
import logging
import socket
import threading
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

import httpx
import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from speech_to_speech.management.store import CONNECTION, KEY, MODEL, PERSON, Conflict, NotFound, Store
from speech_to_speech.model_catalog import Problem

if TYPE_CHECKING:
    from speech_to_speech.api.openai_realtime.service import RealtimeService
    from speech_to_speech.pipeline.session_pipeline import HandlerFactory

logger = logging.getLogger(__name__)

BASE = "/manage/v1"
SUPPORTS = ["connections", "models", "keys", "certificates", "sessions", "usage", "tests", "people", "public_only"]
Fields = dict[str, Any]


def _error(
    status: int, code: str, message: str, field: str | None = None, items: list[str] | None = None
) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "field": field, "items": items or []}}, status)


def _time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _RequireKey:
    """Refuses everything but /health without the key, before reading what was sent."""

    def __init__(self, app: Any, key: str) -> None:
        self.app, self.key = app, key.encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] != f"{BASE}/health":
            headers = dict(scope["headers"])
            scheme, _, given = headers.get(b"authorization", b"").partition(b" ")
            person = headers.get(b"acting-person", b"").decode("latin-1")
            refusal = None
            if scheme.lower() != b"bearer" or not hmac.compare_digest(given.strip(), self.key):
                logger.warning("Management: refused %s %s, wrong or missing key", scope["method"], scope["path"])
                refusal = _error(401, "unauthorized", "Wrong or missing management key.")
            elif not PERSON.fullmatch(person):
                refusal = _error(400, "invalid", "Say who is asking, in the Acting-Person header.", "Acting-Person")
            if refusal:
                await refusal(scope, receive, send)
                return
            scope = {**scope, "state": {**scope.get("state", {}), "person": person}}
        await self.app(scope, receive, send)


def create_management_app(
    store: Store, key: str, service: RealtimeService, factory: HandlerFactory, max_sessions: int
) -> FastAPI:
    app = FastAPI(openapi_url=None)
    app.add_middleware(_RequireKey, key=key)
    testing = threading.Lock()

    @app.exception_handler(Problem)
    async def _on_problem(_: Request, exc: Problem) -> JSONResponse:
        return _error(400, "invalid", exc.message, exc.field)

    @app.exception_handler(Conflict)
    async def _on_conflict(_: Request, exc: Conflict) -> JSONResponse:
        return _error(409, exc.code, exc.message, items=exc.items)

    @app.exception_handler(NotFound)
    async def _on_not_found(_: Request, _exc: NotFound) -> JSONResponse:
        return _error(404, "not_found", "That doesn't exist, or was removed.")

    @app.exception_handler(HTTPException)
    async def _on_http(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "not_found" if exc.status_code == 404 else "invalid", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _on_body(_: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error(400, "invalid", "Send a JSON object.")

    def log(request: Request, what: str, *args: Any) -> None:
        logger.info("Management: %s " + what, request.state.person, *args)

    # ── The part itself ──────────────────────────────────────────────

    @app.get(BASE + "/health")
    def health() -> Fields:
        return {"ok": True}

    @app.get(BASE + "/about")
    def about() -> Fields:
        try:
            number = version("speech-to-speech")
        except PackageNotFoundError:
            number = "unknown"
        return {"part": "s2s", "version": number, "supports": SUPPORTS}

    @app.get(BASE + "/status")
    def status() -> Fields:
        count = len(service.connection_ids)
        checks = [
            {"name": "Sessions", "ok": count < max_sessions, "detail": f"{count} of {max_sessions} in use"},
        ]
        speakers = factory.speaker_args
        if factory.speaker_client is not None:
            try:
                answer = httpx.get(speakers.speaker_id_base_url.rstrip("/") + "/healthz", timeout=3)
                ok, detail = answer.is_success, "It answers" if answer.is_success else f"Error {answer.status_code}"
            except httpx.HTTPError:
                ok, detail = False, "It can't be reached"
            checks.append({"name": "speaker-id", "ok": ok, "detail": detail})
        if (certificates := store.certificates) is not None:
            problem = certificates.list_problem
            checks.append(
                {"name": "Certificate authority", "ok": not problem, "detail": problem or "Revocations are followed"}
            )
            seen = certificates.through_proxy
            detail = "It passes certificates on" if seen else "No connection with the proxy's secret has arrived yet"
            checks.append({"name": "Reverse proxy", "ok": seen, "detail": detail})
        return {"ok": all(c["ok"] for c in checks), "checks": checks}

    # ── Connections, models and keys ─────────────────────────────────

    def add_routes(kind: str) -> None:
        path = f"{BASE}/{kind}s"

        def listing() -> Fields:
            return {"items": store.listing(kind)}

        def one(item_id: str) -> Fields:
            return store.get(kind, item_id)

        def add(request: Request, fields: Fields = Body()) -> Fields:
            item, token = store.add(kind, fields)
            log(request, "added the %s %s (%s)", kind, item["name"], item["id"])
            return {**item, "key": token} if token else item

        def change(request: Request, item_id: str, fields: Fields = Body()) -> Fields:
            item = store.change(kind, item_id, fields)
            log(
                request,
                "changed the %s %s (%s): %s",
                kind,
                item["name"],
                item_id,
                ", ".join(sorted(set(fields) - {"revision"})),
            )
            return item

        def remove(request: Request, item_id: str) -> Fields:
            name = store.remove(kind, item_id)
            log(request, "removed the %s %s (%s)", kind, name, item_id)
            return {"ok": True}

        app.get(path)(listing)
        app.post(path, status_code=201)(add)
        app.get(path + "/{item_id}")(one)
        app.patch(path + "/{item_id}")(change)
        app.delete(path + "/{item_id}")(remove)

    for kind in (CONNECTION, MODEL, KEY):
        add_routes(kind)

    @app.post(BASE + "/keys/{item_id}/replace", status_code=201)
    def replace_key(request: Request, item_id: str) -> Fields:
        item, token = store.replace_key(item_id)
        log(request, "made a new key for %s (%s)", item["name"], item_id)
        return {**item, "key": token}

    @app.delete(BASE + "/keys/{item_id}/certificate")
    def reset_certificate(request: Request, item_id: str) -> Fields:
        log(request, "reset the certificate of %s (%s)", store.reset_certificate(item_id), item_id)
        return {"ok": True}

    # ── Tests. One at a time, as they use the real services ──────────

    def one_test(run: Any) -> Any:
        if not testing.acquire(blocking=False):
            return _error(429, "too_many", "Another test is running. Try again when it's done.")
        try:
            return run()
        finally:
            testing.release()

    @app.post(BASE + "/connections/{item_id}/test")
    def test_connection(item_id: str, fields: Fields = Body(default={})) -> Any:
        from speech_to_speech.management import probe

        connection, voice = store.for_test(item_id)
        voice = fields.get("voice") or voice
        if connection.type in ("openai-tts", "minimax", "elevenlabs") and not (voice and isinstance(voice, str)):
            raise Problem("voice", "Say which voice to test, as no model uses this connection yet.")
        return one_test(lambda: probe.test_connection(connection, factory.args, voice or "unused"))

    @app.post(BASE + "/models/{item_id}/test")
    def test_model(item_id: str) -> Any:
        from speech_to_speech.management import probe

        name = store.get(MODEL, item_id)["name"]
        return one_test(lambda: probe.test_model(store.snapshot(), name, factory.args))

    # ── Sessions ─────────────────────────────────────────────────────

    @app.get(BASE + "/sessions")
    def sessions() -> Fields:
        def view(s: Fields) -> Fields:
            uses = service.uses(s["session_id"])
            return {
                "id": s["session_id"],
                "key": uses and uses.key_id,
                "device": s["device"],
                "model": uses and uses.model_id,
                "state": s["state"],
                "connected_at": _time(s["connected_at"]),
                "turns": s["turns"],
            }

        return {"items": [view(s) for s in service.get_sessions()], "max_sessions": max_sessions}

    @app.delete(BASE + "/sessions/{session_id}")
    def end_session(request: Request, session_id: str) -> Fields:
        if session_id not in service.connection_ids:
            raise NotFound
        service.end_requests.add(session_id)  # the realtime server ends it within a second
        log(request, "ended the session %s", session_id)
        return {"ok": True}

    @app.get(BASE + "/usage")
    def usage() -> Fields:
        return service.get_usage()

    # ── People ───────────────────────────────────────────────────────

    def person_id(person: str) -> str:
        if not PERSON.fullmatch(person):
            raise Problem(None, "That isn't a person's ID.")
        return person

    @app.put(BASE + "/people/{person}")
    def set_person(request: Request, person: str, fields: Fields = Body()) -> Fields:
        blocked = fields.get("blocked")
        if not isinstance(blocked, bool):
            raise Problem("blocked", "Send true or false.")
        store.block(person_id(person), blocked)
        log(request, "%s the person %s", "blocked" if blocked else "unblocked", person)
        return {"ok": True}

    @app.delete(BASE + "/people/{person}")
    def delete_person(request: Request, person: str) -> Fields:
        store.delete_person(person_id(person))
        log(request, "deleted what the person %s owned", person)
        return {"ok": True}

    return app


class Management:
    """The API's port. It's opened first, so that a port in use stops the start."""

    def __init__(self, store: Store, key: str, host: str, port: int) -> None:
        self.store, self.key = store, key
        self.socket = socket.create_server((host, port))
        self.address = self.socket.getsockname()[:2]

    def start(
        self, service: RealtimeService, factory: HandlerFactory, max_sessions: int, stop_event: threading.Event
    ) -> None:
        app = create_management_app(self.store, self.key, service, factory, max_sessions)
        # Its own thread, so that a slow request here never holds up a conversation.
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        server.install_signal_handlers = lambda: None  # type: ignore[attr-defined]

        def stop() -> None:
            stop_event.wait()
            server.should_exit = True

        threading.Thread(target=stop, name="management-stop", daemon=True).start()
        run = {"sockets": [self.socket]}
        threading.Thread(target=server.run, kwargs=run, name="management", daemon=True).start()
        logger.info("Management API on http://%s:%d%s", *self.address, BASE)
