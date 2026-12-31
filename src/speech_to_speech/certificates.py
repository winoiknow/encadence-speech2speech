# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file in the repository root for the full license text.

"""Device certificates (mTLS): reads the one a device presented, follows the CA's revocations, and
gets new ones from step-ca. docs/CERTIFICATES.md explains the setup.

The reverse proxy does the TLS part: it checks the certificate and passes it on in headers. Those count
only together with a secret the proxy adds, so nobody else can make them up. Which key may use which
certificate is decided in management/store.py.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import ssl
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

logger = logging.getLogger(__name__)

MIN_SECRET = 32
TOKEN_LIFETIME_S = 60
CLOCK_SKEW_S = 30
DEFAULT_PROVISIONER = "s2s"


class SetupError(Exception):
    """The certificate settings can't be used."""


class CaProblem(Exception):
    """The CA didn't do its part."""


class BadRequest(Exception):
    """That isn't a certificate request a device may send."""


class Refused(Exception):
    """The key may not be used without a (different) certificate. The text is the code devices get."""


@dataclass(frozen=True)
class Shown:
    """The certificate a device proved itself with."""

    name: str  # the CN. It stays the same when the certificate is renewed
    serial: str  # in hexadecimal, as step-ca's tools show it


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _number(text: str) -> int:
    return int.from_bytes(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)), "big")


def _common_name(cert: x509.Certificate) -> str:
    return next((str(a.value) for a in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)), "")


def _public(key: Any) -> bytes:
    return bytes(key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo))


def read_request(pem: Any) -> x509.CertificateSigningRequest:
    """Only the key counts. The certificate's name is decided here, so a request that asks for one is refused."""
    try:
        csr = x509.load_pem_x509_csr(pem.encode())
        key, signed = csr.public_key(), csr.is_signature_valid
        named = len(list(csr.subject)) or len(csr.extensions)
    except (AttributeError, ValueError, TypeError, UnsupportedAlgorithm, InvalidSignature, x509.DuplicateExtension):
        raise BadRequest("That isn't a certificate request.") from None
    if not (isinstance(key, ec.EllipticCurvePublicKey) and key.curve.name in ("secp256r1", "secp384r1")):
        raise BadRequest("The key must be P-256 or P-384.")
    if not signed:
        raise BadRequest("The request's signature is wrong.")
    if named:
        raise BadRequest("Leave the name and extensions empty.")
    return csr


# What the proxy says in X-Client-Verify when it checked a certificate, and the header the certificate is then in. It has to say
# where to look, because a proxy passes on headers it doesn't know, and a visitor could have made those up.
CERTIFICATE_IN = {"SUCCESS": "x-client-cert", "TRAEFIK": "x-forwarded-tls-client-cert"}


def read_shown(headers: Mapping[str, str]) -> x509.Certificate | None:
    """The certificate the proxy passed on, or None if the device showed none. Raises ValueError if it can't be read.

    nginx sends escaped PEM. Caddy and Traefik send only the base64 in it, Traefik also the issuers after a comma.
    """
    where = CERTIFICATE_IN.get(headers.get("x-client-verify", ""))
    text = unquote(headers.get(where, "")).split(",")[0].strip() if where else ""
    if not text:
        return None
    if text.startswith("-----BEGIN"):
        return x509.load_pem_x509_certificate(text.encode())
    return x509.load_der_x509_certificate(base64.b64decode(text, validate=True))


class Certificates:
    def __init__(self, proxy_secret: str, ca_url: str, ca_roots: str, provisioner: str, key_file: str) -> None:
        """Without a ``key_file`` s2s checks certificates, but doesn't hand them out."""
        if len(proxy_secret) < MIN_SECRET:
            raise SetupError(f"MTLS_PROXY_SECRET must be at least {MIN_SECRET} characters (try: openssl rand -hex 32)")
        if not ca_url.startswith("https://"):
            raise SetupError("CA_URL must be the CA's https:// address")
        if not ca_roots:  # an empty one would mean trusting every public authority
            raise SetupError("CA_ROOTS must be the file with the CA's root certificates")
        self._secret, self.ca_url, self.provisioner = proxy_secret.encode(), ca_url.rstrip("/"), provisioner
        try:
            self._tls = ssl.create_default_context(cafile=ca_roots)
        except (OSError, ValueError) as exc:
            raise SetupError(f"CA_ROOTS can't be used: {exc}") from None
        self._key: ec.EllipticCurvePrivateKey | None = None
        if key_file:
            try:
                jwk = json.loads(Path(key_file).read_text())
                public = ec.EllipticCurvePublicNumbers(_number(jwk["x"]), _number(jwk["y"]), ec.SECP256R1())
                self._key = ec.EllipticCurvePrivateNumbers(_number(jwk["d"]), public).private_key()
                self._key_id = str(jwk["kid"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise SetupError(f"CA_KEY_FILE can't be used: {type(exc).__name__}") from None
        self.through_proxy = False  # whether a request with the right secret has arrived
        self.list_problem: str | None = "Not read yet"

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Certificates | None:
        """None unless MTLS_PROXY_SECRET is set."""

        def setting(name: str) -> str:
            return env.get(name, "").strip()

        if not setting("MTLS_PROXY_SECRET"):
            return None
        return cls(
            setting("MTLS_PROXY_SECRET"),
            setting("CA_URL"),
            setting("CA_ROOTS"),
            setting("CA_PROVISIONER") or DEFAULT_PROVISIONER,
            setting("CA_KEY_FILE"),
        )

    @property
    def can_issue(self) -> bool:
        return self._key is not None

    # ── Checking ─────────────────────────────────────────────────────

    def presented(self, headers: Mapping[str, str]) -> Shown | None:
        """The certificate the proxy checked on this connection, if any."""
        given = headers.get("x-client-proxy", "")
        if not hmac.compare_digest(given.encode(), self._secret):
            if given:
                logger.warning(
                    "X-Client-Proxy doesn't have the value of MTLS_PROXY_SECRET, so certificates are ignored"
                )
            return None
        self.through_proxy = True
        try:
            cert = read_shown(headers)
            name = _common_name(cert) if cert else ""
        except ValueError:
            logger.warning("The proxy sent a certificate that can't be read")
            return None
        if cert is None:
            return None
        if not name:
            logger.warning("The proxy sent a certificate without a name")
            return None
        return Shown(name, format(cert.serial_number, "x"))

    # ── The CA ───────────────────────────────────────────────────────

    def _ca(self) -> httpx.Client:
        return httpx.Client(verify=self._tls, timeout=15)

    def revoked(self) -> set[str] | None:
        """Serial numbers on the CA's revocation list, or None if it can't be read now."""
        before = self.list_problem
        found = None
        try:
            with self._ca() as http:
                answer = http.get(f"{self.ca_url}/1.0/crl")
            if answer.status_code in (404, 501):
                self.list_problem = "The CA doesn't publish a revocation list. Turn on “crl” in its ca.json"
            else:
                answer.raise_for_status()
                found = {format(c.serial_number, "x") for c in x509.load_der_x509_crl(answer.content)}
                self.list_problem = None
        except httpx.HTTPStatusError as exc:
            self.list_problem = f"The CA answered {exc.response.status_code}"
        except httpx.HTTPError as exc:
            untrusted = "CERTIFICATE_VERIFY_FAILED" in str(exc)
            self.list_problem = "The CA's own certificate isn't trusted" if untrusted else "The CA can't be reached"
        except ValueError:
            self.list_problem = "The CA's revocation list can't be read"
        if self.list_problem != before:
            if self.list_problem:
                logger.warning("Certificates: %s. Those revoked earlier stay refused", self.list_problem)
            else:
                logger.info("Certificates: following the CA's revocation list")
        return found

    def _token(self, audience: str, subject: str, digest: bytes) -> str:
        assert self._key is not None
        now = int(time.time())
        claims = {
            "iss": self.provisioner,
            "aud": audience,
            "sub": subject,
            "jti": secrets.token_hex(16),
            "iat": now,
            "nbf": now - CLOCK_SKEW_S,
            "exp": now + TOKEN_LIFETIME_S,
            "cnf": {"x5rt#S256": _b64(digest)},  # good for this one request only
        }
        header = {"alg": "ES256", "typ": "JWT", "kid": self._key_id}
        signed = ".".join(_b64(json.dumps(part).encode()) for part in (header, claims))
        r, s = decode_dss_signature(self._key.sign(signed.encode(), ec.ECDSA(SHA256())))
        return f"{signed}.{_b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"

    def issue(self, name: str, csr: x509.CertificateSigningRequest) -> str:
        """Has step-ca sign this one request, under that name. Returns the chain."""
        sign = f"{self.ca_url}/1.0/sign"
        token = self._token(sign, name, hashlib.sha256(csr.public_bytes(Encoding.DER)).digest())
        try:
            with self._ca() as http:
                answer = http.post(sign, json={"csr": csr.public_bytes(Encoding.PEM).decode(), "ott": token})
        except httpx.HTTPError as exc:
            raise CaProblem(f"The CA can't be reached: {type(exc).__name__}") from None
        if answer.status_code != 201:
            raise CaProblem(f"The CA answered {answer.status_code}: {answer.text[:300]}")
        try:
            chain = [x509.load_pem_x509_certificate(c.encode()) for c in answer.json()["certChain"]]
            uses = list(chain[0].extensions.get_extension_for_class(x509.ExtendedKeyUsage).value)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, x509.ExtensionNotFound) as exc:
            raise CaProblem(f"The CA's answer can't be used: {type(exc).__name__}") from None
        # A mistake in the CA's settings should show up here, not as a device that can't connect.
        fits = _public(chain[0].public_key()) == _public(csr.public_key())
        if _common_name(chain[0]) != name or uses != [ExtendedKeyUsageOID.CLIENT_AUTH] or not fits:
            raise CaProblem("The CA's certificate isn't the one asked for. Check the provisioner's template")
        return "".join(c.public_bytes(Encoding.PEM).decode() for c in chain)


def new_ca_key(provisioner: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A key for asking step-ca for certificates, and the provisioner to add to its ca.json."""
    numbers = ec.generate_private_key(ec.SECP256R1()).private_numbers()
    x, y = (n.to_bytes(32, "big") for n in (numbers.public_numbers.x, numbers.public_numbers.y))
    public = {"kty": "EC", "crv": "P-256", "x": _b64(x), "y": _b64(y)}
    kid = _b64(hashlib.sha256(json.dumps(public, sort_keys=True, separators=(",", ":")).encode()).digest())
    public |= {"use": "sig", "alg": "ES256", "kid": kid}
    return {**public, "d": _b64(numbers.private_value.to_bytes(32, "big"))}, {
        "type": "JWK",
        "name": provisioner,
        "key": public,
        # No renewing at the CA itself: devices renew here, where a removed one is refused.
        "claims": {
            "minTLSCertDuration": "1h",
            "defaultTLSCertDuration": "2160h",
            "maxTLSCertDuration": "2160h",
            "disableRenewal": True,
        },
        "options": {"x509": {"templateFile": "config/templates/certs/x509/voice-device.tpl"}},
    }
