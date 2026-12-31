"""Device certificates: who gets in, what ties a key to a certificate, revoking and issuing."""

import asyncio
import base64
import datetime
import hashlib
import http.server
import json
import sqlite3
import ssl
import threading
from urllib.parse import quote

import httpx
import pytest
import websockets
import yaml
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from speech_to_speech.api.openai_realtime import websocket_router
from speech_to_speech.certificates import Certificates, Refused, SetupError, Shown, new_ca_key
from speech_to_speech.management import __main__ as command
from speech_to_speech.management import store as store_module
from speech_to_speech.management.setup import prepare
from speech_to_speech.management.store import StoreError
from speech_to_speech.model_catalog import ModelsFileError
from tests.test_management import KEY, Console, _closed, _env, _error, _find, _start
from tests.test_management import api as api  # noqa: F401
from tests.test_management import store as store  # noqa: F401
from tests.test_model_catalog import FILE, SECRET
from tests.test_model_isolation import rig as rig  # noqa: F401
from tests.test_model_isolation import stress

PROXY = "proxy-secret-" + "p" * 32
NOW = datetime.datetime.now(datetime.timezone.utc)
DAY = datetime.timedelta(days=1)


def _name(cn):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)] if cn else [])


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class StandInCA:
    """Behaves like step-ca for the three requests s2s makes, and checks its token as strictly."""

    def __init__(self, folder):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.root = self._cert("Test Root", self.key.public_key(), ca=True)
        (folder / "roots.pem").write_bytes(self.root.public_bytes(Encoding.PEM))
        own = ec.generate_private_key(ec.SECP256R1())
        chain = self._cert("localhost", own.public_key(), dns="localhost").public_bytes(Encoding.PEM)
        pem = folder / "server.pem"
        pem.write_bytes(own.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()) + chain)
        private, self.provisioner = new_ca_key("s2s")
        (folder / "ca-key.json").write_text(json.dumps(private))
        self.revoked, self.crl_status, self.wrong_name = [], 200, None
        ca = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self._answer(ca.crl_status, ca.crl() if ca.crl_status == 200 else b"")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                self._answer(*ca.sign(body))

            def _answer(self, status, data):
                self.send_response(status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(pem)
        self.server.socket = tls.wrap_socket(self.server.socket, server_side=True)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.env = {
            "MTLS_PROXY_SECRET": PROXY,
            "CA_URL": f"https://localhost:{self.server.server_port}",
            "CA_ROOTS": str(folder / "roots.pem"),
            "CA_KEY_FILE": str(folder / "ca-key.json"),
        }

    def _cert(self, cn, public, ca=False, dns=None):
        b = x509.CertificateBuilder().subject_name(_name(cn)).issuer_name(_name("Test Root")).public_key(public)
        b = b.serial_number(x509.random_serial_number()).not_valid_before(NOW - DAY).not_valid_after(NOW + 90 * DAY)
        b = b.add_extension(x509.BasicConstraints(ca, None), True)
        b = b.add_extension(x509.SubjectKeyIdentifier.from_public_key(public), False)
        b = b.add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()), False)
        if ca:
            b = b.add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), True)
        if dns:
            b = b.add_extension(x509.SubjectAlternativeName([x509.DNSName(dns)]), False)
        elif not ca:
            b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), False)
        return b.sign(self.key, SHA256())

    def device(self, cn):
        """A certificate from this CA that s2s had nothing to do with, such as a phone's."""
        return self._cert(cn, ec.generate_private_key(ec.SECP256R1()).public_key())

    def crl(self):
        b = x509.CertificateRevocationListBuilder().issuer_name(_name("Test Root"))
        b = b.last_update(NOW - DAY).next_update(NOW + DAY)
        for serial in self.revoked:
            b = b.add_revoked_certificate(
                x509.RevokedCertificateBuilder().serial_number(serial).revocation_date(NOW).build()
            )
        return b.sign(self.key, SHA256()).public_bytes(Encoding.DER)

    def sign(self, body):
        head, claims, signature = body["ott"].split(".")
        header, token = json.loads(_unb64(head)), json.loads(_unb64(claims))
        jwk = self.provisioner["key"]
        x, y = (int.from_bytes(_unb64(jwk[c]), "big") for c in "xy")
        r, s = (int.from_bytes(part, "big") for part in (_unb64(signature)[:32], _unb64(signature)[32:]))
        ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key().verify(
            encode_dss_signature(r, s), f"{head}.{claims}".encode(), ec.ECDSA(SHA256())
        )
        csr = x509.load_pem_x509_csr(body["csr"].encode())
        digest = hashlib.sha256(csr.public_bytes(Encoding.DER)).digest()
        assert (
            header["kid"] == jwk["kid"] and token["iss"] == "s2s" and token["aud"] == self.env["CA_URL"] + "/1.0/sign"
        )
        assert _unb64(token["cnf"]["x5rt#S256"]) == digest and token["exp"] - token["iat"] == 60
        cert = self._cert(self.wrong_name or token["sub"], csr.public_key())
        pems = [c.public_bytes(Encoding.PEM).decode() for c in (cert, self.root)]
        return 201, json.dumps({"crt": pems[0], "certChain": pems}).encode()


@pytest.fixture
def ca(tmp_path):
    ca = StandInCA(tmp_path)
    yield ca
    ca.server.shutdown()
    ca.server.server_close()


def _proxied(cert=None, **changes):
    """The headers of a request that came through the proxy."""
    headers = {"X-Client-Proxy": PROXY, "X-Client-Verify": "NONE", "X-Client-Cert": ""}
    if cert:
        headers |= {"X-Client-Verify": "SUCCESS", "X-Client-Cert": quote(cert.public_bytes(Encoding.PEM).decode())}
    return {**headers, **changes}


def _request(cn=None, curve=None):
    key = ec.generate_private_key(curve or ec.SECP256R1())
    csr = x509.CertificateSigningRequestBuilder().subject_name(_name(cn)).sign(key, SHA256())
    return key, csr.public_bytes(Encoding.PEM).decode()


# ── Reading what the proxy says ──────────────────────────────────────


def test_only_the_proxys_word_counts(ca):
    checks = Certificates.from_env(ca.env)
    phone = ca.device("phone-1")
    lower = {k.lower(): v for k, v in _proxied(phone).items()}
    for changes in (
        {"x-client-proxy": "wrong"},
        {"x-client-proxy": ""},
        {"x-client-verify": "NONE"},
        {"x-client-verify": "FAILED:expired"},
        {"x-client-cert": "nonsense"},
        {"x-client-cert": ""},
        {"x-client-cert": quote(ca.device("").public_bytes(Encoding.PEM).decode())},
    ):
        assert checks.presented({**lower, **changes}) is None, changes
    assert checks.presented({}) is None
    assert checks.presented(lower) == Shown("phone-1", format(phone.serial_number, "x"))


def test_caddy_and_traefik_pass_a_certificate_on_their_own_way(ca):
    checks = Certificates.from_env(ca.env)
    phone = ca.device("phone-1")
    shown = Shown("phone-1", format(phone.serial_number, "x"))
    bare = base64.b64encode(phone.public_bytes(Encoding.DER)).decode()
    caddy = {"x-client-proxy": PROXY, "x-client-verify": "SUCCESS", "x-client-cert": bare}
    traefik = {
        "x-client-proxy": PROXY,
        "x-client-verify": "TRAEFIK",
        "x-forwarded-tls-client-cert": f"{bare},{bare[::-1]}",
    }
    assert checks.presented(caddy) == checks.presented(traefik) == shown
    for headers in (
        {**caddy, "x-client-cert": ""},
        {**caddy, "x-client-cert": "!junk"},
        {**traefik, "x-forwarded-tls-client-cert": ""},
        {**traefik, "x-client-verify": "NONE"},
        # Behind another proxy, a visitor can add Traefik's header.
        {**caddy, "x-client-cert": "", "x-forwarded-tls-client-cert": bare},
    ):
        assert checks.presented(headers) is None, headers


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"MTLS_PROXY_SECRET": "short"}, "MTLS_PROXY_SECRET"),
        ({"CA_URL": "http://ca"}, "CA_URL"),
        ({"CA_ROOTS": "nowhere.pem"}, "CA_ROOTS"),
        ({"CA_ROOTS": ""}, "CA_ROOTS"),
        ({"CA_KEY_FILE": "nowhere.json"}, "CA_KEY_FILE"),
    ],
)
def test_wrong_settings_stop_the_start(ca, tmp_path, changes, message):
    with pytest.raises(SetupError, match=message):
        Certificates.from_env({**ca.env, **changes})
    with pytest.raises(StoreError, match=message):
        prepare(_env(tmp_path, **{**ca.env, **changes}), None)


def test_a_models_file_alone_cant_ask_for_certificates(tmp_path):
    env = _env(tmp_path, UNIFIED_SYSTEM_ACCESS=None)
    file = yaml.safe_load(FILE)
    file["models"]["home"]["certificates"] = "required"
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(file), "utf-8")
    with pytest.raises(ModelsFileError, match="certificates: needs the database"):
        prepare(env, None)


# ── What ties a key to a certificate ─────────────────────────────────


def test_the_first_certificate_ties_the_key(store):  # noqa: F811
    pixel = next(k for k in store.listing("key") if k["name"] == "pixel")
    assert pixel["certificate"] is None
    use = lambda shown, required=False: store.use_certificate(pixel["id"], shown, required)  # noqa: E731
    assert use(None) is False
    with pytest.raises(Refused, match="certificate_required"):
        use(None, required=True)
    assert use(Shown("phone-1", "aa")) is True
    tied = store.get("key", pixel["id"])["certificate"]
    assert (tied["name"], tied["serial"]) == ("phone-1", "aa") and tied["since"].endswith("Z")
    for shown, reason in ((None, "certificate_required"), (Shown("phone-2", "bb"), "certificate_mismatch")):
        with pytest.raises(Refused, match=reason):
            use(shown)
    assert use(Shown("phone-1", "cc")) is True  # renewed
    assert store.get("key", pixel["id"])["certificate"] == {**tied, "serial": "cc"}
    store.replace_key(pixel["id"])  # a new key is no way around it
    with pytest.raises(Refused, match="certificate_required"):
        use(None)
    store.reset_certificate(pixel["id"])
    assert use(None) is False and use(Shown("phone-2", "bb")) is True


def test_a_revoked_certificate_stays_refused(tmp_path):
    store = _start(tmp_path)
    key = store.listing("key")[0]["id"]
    store.use_certificate(key, Shown("phone-1", "aa"), True)
    store.revoke_certificates({"aa", "ff"})
    store.revoke_certificates(set())
    store.close()
    store = _start(tmp_path)
    with pytest.raises(Refused, match="certificate_revoked"):
        store.use_certificate(key, Shown("phone-1", "aa"), False)
    store.reset_certificate(key)
    with pytest.raises(Refused, match="certificate_revoked"):  # nor can it tie the key again
        store.use_certificate(key, Shown("phone-1", "aa"), False)
    assert store.use_certificate(key, Shown("phone-1", "bb"), False)
    store.close()


def test_the_setting_needs_the_setup(api, store, ca):  # noqa: F811
    model = _find(api, "models", "home")
    assert model["certificates"] == "off"
    path = f"models/{model['id']}"
    assert _error(api.patch(path, json={"revision": 1, "certificates": "optional"})) == (400, "invalid", "certificates")
    assert _error(api.patch(path, json={"revision": 1, "certificates": "yes"})) == (400, "invalid", "certificates")
    store.certificates = Certificates.from_env(ca.env)
    assert api.patch(path, json={"revision": 1, "certificates": "optional"}).json()["certificates"] == "optional"
    checks = {c["name"]: c["ok"] for c in api.get("status").json()["checks"]}
    assert checks["Certificate authority"] is checks["Reverse proxy"] is False  # nothing heard yet
    store.certificates.revoked()
    store.certificates.presented({k.lower(): v for k, v in _proxied().items()})
    assert api.get("status").json()["ok"]
    # Without the setup, other settings can still be changed.
    store.certificates = None
    assert api.patch(path, json={"revision": 2, "speed": 1.1}).status_code == 200


def test_resetting_through_the_api_and_the_command(api, store, tmp_path, monkeypatch, capsys):  # noqa: F811
    key = _find(api, "keys", "pixel")["id"]
    for name, value in _env(tmp_path).items():
        monkeypatch.setenv(name, value)
    for reset in (
        lambda: api.delete(f"keys/{key}/certificate"),
        lambda: command.main(["reset-certificate", key]),
    ):
        store.use_certificate(key, Shown("phone-1", "aa"), True)
        assert store.snapshot().authenticate(SECRET).certificate == "phone-1"
        reset()
        assert store.snapshot().authenticate(SECRET).certificate is None
    assert _error(api.delete("keys/nope/certificate")) == (404, "not_found", None)
    file = tmp_path / "new-key.json"
    command.main(["new-ca-key", str(file)])
    printed = capsys.readouterr().out
    assert '"name": "s2s"' in printed and json.loads(file.read_text())["d"] not in printed
    with pytest.raises(SystemExit):
        command.main(["new-ca-key", str(file)])  # never overwrites one


def test_a_database_from_before_certificates(tmp_path, monkeypatch):
    old = store_module.SCHEMA.replace("  cert_name TEXT, cert_serial TEXT, cert_since TEXT,", "  --")
    old = old.replace("CREATE TABLE revoked (serial TEXT PRIMARY KEY);\n", "")
    assert "cert_" not in old and "revoked" not in old
    store = _start(tmp_path)
    before = {k: store.listing(k) for k in ("connection", "model", "key")}
    rows = store._db.execute("SELECT id,kind,name,owner,revision,data,secret,last_used FROM items").fetchall()
    store.close()
    path = tmp_path / "data" / "s2s.db"
    for part in ("", "-wal", "-shm"):
        (tmp_path / "data" / f"s2s.db{part}").unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript(old + "PRAGMA user_version=1;")
    for row in rows:
        data = {k: v for k, v in json.loads(row[5]).items() if k != "certificates"}
        db.execute("INSERT INTO items VALUES (?,?,?,?,?,?,?,?)", (*row[:5], json.dumps(data), *row[6:]))
    db.commit()
    db.close()
    for _ in range(2):
        store = _start(tmp_path)
        assert {k: store.listing(k) for k in before} == before
        assert store.use_certificate(before["key"][0]["id"], None, False) is False
        store.close()


# ── The CA ───────────────────────────────────────────────────────────


def test_following_revocations(ca):
    checks = Certificates.from_env(ca.env)
    assert checks.list_problem and checks.revoked() == set() and checks.list_problem is None
    ca.revoked = [255, 4096]
    assert checks.revoked() == {"ff", "1000"}
    for status, words in ((404, "doesn't publish"), (500, "answered 500")):
        ca.crl_status = status
        assert checks.revoked() is None and words in checks.list_problem
    ca.server.shutdown()
    ca.server.server_close()
    assert checks.revoked() is None and "can't be reached" in checks.list_problem


# ── Real connections ─────────────────────────────────────────────────


async def _connect(r, model, headers=None):
    ws = await websockets.connect(
        f"{r.url}?model={model}",
        additional_headers={"Authorization": f"Bearer {stress.device_key(model)}", **(headers or {})},
    )
    first = json.loads(await asyncio.wait_for(ws.recv(), 20))
    return ws, first["type"] == "s2s.security" and first["client_certificate"]


async def _refused(r, model, headers=None):
    with pytest.raises(websockets.ConnectionClosed) as closed:
        await _connect(r, model, headers)
    return closed.value.rcvd.code, closed.value.rcvd.reason


@pytest.fixture
def secured(rig, ca, monkeypatch):  # noqa: F811
    """A running server; alpha needs certificates, beta takes them, gamma ignores them."""
    monkeypatch.setattr(websocket_router, "REVOCATIONS_CHECK_S", 0.2)
    r = rig(managed=KEY, more_env=ca.env)
    console = Console(r)
    for model, rule in (("alpha", "required"), ("beta", "optional")):
        path = f"models/{console.find('models', model)['id']}"
        assert console.http.patch(path, json={"revision": 1, "certificates": rule}).status_code == 200
    r.console = console
    return r


def test_who_gets_in(secured, ca):
    r, phone, other = secured, ca.device("phone-1"), ca.device("phone-2")

    async def scenario():
        assert await _refused(r, "alpha") == (4003, "certificate_required")
        assert await _refused(r, "alpha", _proxied()) == (4003, "certificate_required")
        forged = _proxied(phone, **{"X-Client-Proxy": "guess"})
        assert await _refused(r, "alpha", forged) == (4003, "certificate_required")
        ws, verified = await _connect(r, "alpha", _proxied(phone))
        assert verified
        assert await _refused(r, "alpha", _proxied(other)) == (4003, "certificate_mismatch")

        # Optional: the key alone works until the device first shows a certificate. Then it doesn't,
        # and whoever was connected with the key alone is put out.
        early, verified = await _connect(r, "beta", _proxied())
        assert not verified
        mine, verified = await _connect(r, "beta", _proxied(phone))
        assert verified and await _closed(early, 3) == 4003
        assert await _refused(r, "beta", _proxied()) == (4003, "certificate_required")
        assert await _closed(mine, 0.6) is None

        # Off: nothing is looked at, nothing is tied.
        ws2, verified = await _connect(r, "gamma", _proxied(phone))
        assert not verified and r.console.find("keys", "device-gamma")["certificate"] is None
        for open_ in (ws, mine, ws2):
            await open_.close()

    asyncio.run(scenario())


def test_revoking_at_the_ca_ends_the_conversation(secured, ca):
    phone = ca.device("phone-1")

    async def scenario():
        ws, _ = await _connect(secured, "alpha", _proxied(phone))
        same, _ = await _connect(secured, "gamma", _proxied(phone))
        ca.revoked.append(phone.serial_number)
        assert await _closed(ws, 4) == 4003
        assert await _refused(secured, "alpha", _proxied(phone)) == (4003, "certificate_revoked")
        ca.crl_status = 500  # the CA having trouble doesn't let it back in
        await asyncio.sleep(0.5)
        assert await _refused(secured, "alpha", _proxied(phone)) == (4003, "certificate_revoked")
        assert await _closed(same, 0.3) is None  # that model doesn't look at certificates
        await same.close()

    asyncio.run(scenario())


def test_a_device_gets_its_certificate_here(secured, ca):
    r, url = secured, secured.url.replace("ws://", "http://").replace("/realtime", "/certificate")

    def ask(model, csr, headers=None):
        key = {"Authorization": f"Bearer {stress.device_key(model)}"}
        return httpx.post(url, json={"csr": csr}, headers={**key, **(headers or {})}, timeout=20)

    key, csr = _request()
    assert ask("nobody", csr).status_code == 401
    assert (ask("gamma", csr).status_code, ask("gamma", csr).json()["detail"]) == (403, "certificate_not_needed")
    other_key = _request(curve=ec.SECP521R1())[1]
    for wrong in ("nonsense", None, 5, _request("admin")[1], other_key):
        assert ask("alpha", wrong).status_code == 400, wrong
    answer = ask("alpha", csr)
    assert answer.status_code == 200, answer.text
    cert = x509.load_pem_x509_certificates(answer.json()["certificate"].encode())[0]
    device = r.console.find("keys", "device-alpha")
    raw = Encoding.DER, PublicFormat.SubjectPublicKeyInfo
    assert cert.subject == _name(device["id"]) and device["certificate"] is None  # tied at first use
    assert cert.public_key().public_bytes(*raw) == key.public_key().public_bytes(*raw)

    async def scenario():
        ws, verified = await _connect(r, "alpha", _proxied(cert))
        assert verified
        await ws.close()

    asyncio.run(scenario())
    # From here a stolen key alone can't get one, but the device can renew.
    assert (ask("alpha", csr).status_code, ask("alpha", csr).json()["detail"]) == (403, "certificate_required")
    assert ask("alpha", csr, _proxied(cert)).status_code == 200
    ca.wrong_name = "admin"
    assert ask("alpha", csr, _proxied(cert)).status_code == 502
    ca.wrong_name = None
    assert [ask("alpha", csr, _proxied(cert)).status_code for _ in range(3)] == [200, 200, 429]


def test_a_phones_own_certificate_isnt_replaced(store):  # noqa: F811
    """It has one from the tools server, under another name."""
    key, shown = store.listing("key")[0]["id"], Shown("phone-1", "aa")
    store._db.execute("UPDATE items SET data=json_set(data, '$.certificates', 'optional') WHERE kind='model'")
    assert store.certificate_name(key, None) == key
    store.use_certificate(key, shown, False)
    with pytest.raises(Refused, match="certificate_not_needed"):
        store.certificate_name(key, shown)
