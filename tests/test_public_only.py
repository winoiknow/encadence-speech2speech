# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Services that someone other than an admin entered can't reach into the local network."""

from __future__ import annotations

import http.server
import socket
import threading

import httpx
import pytest

from speech_to_speech.management.probe import test_connection as probe
from speech_to_speech.management.store import _connection as reads
from speech_to_speech.model_catalog import Problem, check_connection
from speech_to_speech.utils import public_only
from speech_to_speech.utils.ws_client import WSClient
from tests.test_model_catalog import base  # noqa: F401

TYPES = ["openai-stt", "openai-llm", "hermes", "openai-tts", "minimax", "elevenlabs"]


@pytest.mark.parametrize(
    "address, public",
    [
        ("8.8.8.8", True),
        ("2606:4700::1111", True),
        ("::ffff:8.8.8.8", True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("172.17.0.1", False),
        ("192.168.1.10", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),
        ("224.0.0.1", False),
        ("255.255.255.255", False),
        ("::1", False),
        ("::", False),
        ("fe80::1%eth0", False),
        ("fd00::1", False),
        ("::ffff:192.168.1.10", False),
        ("::192.168.1.10", False),
        ("64:ff9b::c0a8:115", False),
        ("2002:c0a8:115::", False),
    ],
)
def test_which_addresses_are_public(address, public):
    assert public_only.is_public(address) is public


def _names(monkeypatch, **table):
    """A name server that gives the next answer each time it's asked, and records where connections go."""
    real, went = socket.getaddrinfo, []

    def look_up(host, port, *args, **kwargs):
        if host not in table:
            went.append(host)
            return real(host, port, *args, **kwargs)
        answers = table[host]
        found = answers.pop(0) if len(answers) > 1 else answers[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in found]

    monkeypatch.setattr(socket, "getaddrinfo", look_up)
    return went


def test_one_local_address_among_several_is_enough(monkeypatch):
    _names(monkeypatch, **{"mixed.test": [["8.8.8.8", "192.168.1.5"]]})
    with pytest.raises(public_only.NotPublic):
        public_only.public_address("mixed.test", 443)


def test_it_connects_to_what_it_checked(monkeypatch):
    """The name leads to the internet when it's checked, and into the network right after."""
    _names(monkeypatch, **{"rebind.test": [["8.8.8.8"], ["127.0.0.1"]]})
    sent = []

    def answer(request):
        sent.append(request)
        return httpx.Response(200, json={})

    client = httpx.Client(transport=public_only._PublicTransport(httpx.MockTransport(answer)))
    r = client.post("https://rebind.test/v1/x", json={"a": 1})
    assert r.request.url.host == "rebind.test"  # as far as the caller can tell
    (request,) = sent
    assert request.url.host == "8.8.8.8" and request.headers["host"] == "rebind.test"
    assert request.extensions["sni_hostname"] == "rebind.test" and request.read() == b'{"a":1}'
    with pytest.raises(httpx.ConnectError, match="local network"):
        client.get("https://rebind.test/v1/x")


def test_a_redirect_doesnt_help(monkeypatch):
    _names(monkeypatch, **{"out.test": [["8.8.8.8"]], "in.test": [["192.168.1.1"]]})

    def redirect(to):
        return public_only._PublicTransport(
            httpx.MockTransport(lambda _: httpx.Response(302, headers={"location": to}))
        )

    for to in ("https://in.test/", "http://out.test/", "https://127.0.0.1/"):
        with pytest.raises(httpx.ConnectError):
            httpx.Client(transport=redirect(to), follow_redirects=True).get("https://out.test/")


@pytest.fixture
def local_server():
    """Counts every connection that reaches it, also one that fails right after."""
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _hit(self):
            self.send_response(200)
            self.end_headers()

        do_GET = do_POST = _hit

        def log_message(self, *_):
            pass

    class Server(http.server.ThreadingHTTPServer):
        def verify_request(self, request, client_address):
            hits.append(client_address)
            return True

        def handle_error(self, *_):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port, hits
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("kind", TYPES)
def test_every_kind_of_service_is_held_back(kind, local_server, base, monkeypatch):  # noqa: F811
    """With the setting nothing arrives; without it the same service gets through, so the test can fail."""
    port, hits = local_server
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
    secure, plain = ("wss", "ws") if kind == "minimax" else ("https", "http")

    def make(scheme, **more):
        model = {"model": "m"} if kind == "openai-llm" else {}
        return reads.validate_python(
            {"type": kind, "url": f"{scheme}://localhost:{port}", "api_key": "k" * 20, **model, **more}
        )

    result = probe(make(secure, public_only=True), base, "v")
    assert not result["ok"] and not hits, (result, hits)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name)
    for scheme in (secure, plain):
        hits.clear()
        probe(make(scheme), base, "v")
        assert hits, scheme
    with pytest.raises(Problem) as refused:
        check_connection(make(plain, public_only=True))
    assert refused.value.field == "url"


def test_the_websocket_goes_to_what_was_checked(monkeypatch):
    _names(monkeypatch, **{"rebind.test": [["8.8.8.8"], ["127.0.0.1"]]})
    went = []

    def connect(address, timeout):
        went.append(address)
        raise OSError("far enough")

    monkeypatch.setattr(socket, "create_connection", connect)
    for url in ("wss://rebind.test/x", "wss://rebind.test/x", "ws://rebind.test/x"):
        with pytest.raises(OSError):
            WSClient(url, public_only=True)
    assert went == [("8.8.8.8", 443)]
