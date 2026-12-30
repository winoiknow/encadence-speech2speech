# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Connections that may only lead to the internet, never into the network s2s runs in.

For services whose address was entered by someone who isn't an admin. The name is looked up for each
request and the connection goes to exactly the address that was checked, so a name that leads
somewhere else a moment later gets nowhere.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any

import httpx

NOT_PUBLIC = "This service may only be on the internet, and its address leads into the local network."
NOT_ENCRYPTED = "This service may only be used with https:// or wss://."

# These carry an IPv4 address inside, which the network may turn back into a local one.
_CARRIERS = [ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32", "::/96")]


class NotPublic(OSError):
    """The address isn't one on the internet."""


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.partition("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif any(ip in net for net in _CARRIERS):
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def public_address(host: str, port: int) -> str:
    """Where to connect to. Refuses if any of the name's addresses is local."""
    found = [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    if not found or not all(is_public(a) for a in found):
        raise NotPublic(NOT_PUBLIC)
    return found[0]


class _PublicTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        self._inner = inner or httpx.HTTPTransport(trust_env=False)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.scheme != "https":
            raise httpx.ConnectError(NOT_ENCRYPTED, request=request)
        try:
            address = public_address(url.host, url.port or 443)
        except OSError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        # A copy, as httpx still needs the original for redirects. The Host header and the certificate
        # check keep the name.
        direct = httpx.Request(
            request.method,
            url.copy_with(host=address),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": url.host},
        )
        return self._inner.handle_request(direct)

    def close(self) -> None:
        self._inner.close()


def http_client(public_only: bool, **options: Any) -> httpx.Client:
    """An ordinary client, or one that only reaches the internet."""
    if not public_only:
        return httpx.Client(**options)
    return httpx.Client(
        transport=_PublicTransport(), trust_env=False, **options
    )  # a proxy would connect for us, unchecked
