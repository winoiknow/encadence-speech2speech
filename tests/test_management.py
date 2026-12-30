"""The management API: what it stores, what it refuses, and what happens to open conversations."""

import asyncio
import json
import os
import sqlite3
import stat
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import websockets
from fastapi.testclient import TestClient

from speech_to_speech.api.openai_realtime import websocket_router
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.management import __main__ as command
from speech_to_speech.management.api import create_management_app
from speech_to_speech.management.setup import prepare
from speech_to_speech.management.store import Store, StoreError, is_set_up
from speech_to_speech.model_catalog import ModelCatalog, ModelsFileError
from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent
from tests.test_model_catalog import FILE, OTHER, SECRET
from tests.test_model_catalog import base as base  # noqa: F401
from tests.test_model_isolation import rig as rig  # noqa: F401
from tests.test_model_isolation import stress

KEY = "m" * 32
SECRETS = "s" * 32


def _env(tmp_path, **changes):
    (tmp_path / "models.yaml").write_text(FILE, encoding="utf-8")
    env = {
        "UNIFIED_SYSTEM_ACCESS": "True",
        "MANAGEMENT_API_KEY": KEY,
        "MANAGEMENT_PORT": "0",
        "S2S_SECRETS_KEY": SECRETS,
        "S2S_DATA_DIR": str(tmp_path / "data"),
        "S2S_MODELS_FILE": str(tmp_path / "models.yaml"),
    }
    return {k: v for k, v in {**env, **changes}.items() if v is not None}


def _start(tmp_path, **changes):
    catalog, management = prepare(_env(tmp_path, **changes), None)
    if management:
        management.socket.close()
    return catalog


@pytest.fixture
def store(tmp_path):
    store = _start(tmp_path)
    yield store
    store.close()


@pytest.fixture
def api(store):
    service = RealtimeService()
    factory = SimpleNamespace(speaker_args=None, speaker_client=None, args=None)
    app = create_management_app(store, KEY, service, factory, 4)
    headers = {"Authorization": f"Bearer {KEY}", "Acting-Person": "admin-1"}
    client = TestClient(app, base_url="http://test/manage/v1/", headers=headers, raise_server_exceptions=False)
    client.service = service
    return client


def _find(api, kind, name):
    return next(i for i in api.get(kind).json()["items"] if i["name"] == name)


def _error(response):
    error = response.json()["error"]
    return response.status_code, error["code"], error["field"]


# ── Starting ─────────────────────────────────────────────────────────


def test_without_the_switch_nothing_changes(tmp_path):
    catalog, management = prepare(_env(tmp_path, UNIFIED_SYSTEM_ACCESS=None), None)
    assert isinstance(catalog, ModelCatalog) and management is None
    assert prepare({"S2S_DATA_DIR": str(tmp_path / "data")}, None) == (None, None)
    assert not (tmp_path / "data").exists()


def test_the_models_file_moves_into_the_database(tmp_path, base):  # noqa: F811
    before = prepare(_env(tmp_path, UNIFIED_SYSTEM_ACCESS="False"), None)[0]
    store = _start(tmp_path)
    after = store.snapshot()
    assert sorted(after.model_names) == sorted(before.model_names)
    for token, models in ((SECRET, ("skylar", "home")), (OTHER, ("home",))):
        assert after.authenticate(token).models == models == before.authenticate(token).models
    for name in before.model_names:
        for part in ("responses_api_language_model", "remote_openai_stt", "remote_openai_tts", "minimax_tts"):
            old, new = (vars(getattr(c.apply(name, base), f"{part}_handler_kwargs")) for c in (before, after))
            assert {k: v for k, v in old.items() if k != "limiter"} == {k: v for k, v in new.items() if k != "limiter"}
    store.close()


def test_the_database_stays_in_use_with_the_switch_off(tmp_path):
    store = _start(tmp_path)
    store.remove("key", next(k["id"] for k in store.listing("key") if k["name"] == "pixel"))
    store.close()
    again = _start(tmp_path, UNIFIED_SYSTEM_ACCESS="False")
    assert again.snapshot().authenticate(SECRET) is None  # though it's still in the file
    assert again.snapshot().authenticate(OTHER)
    again.close()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"MANAGEMENT_API_KEY": "short"}, "MANAGEMENT_API_KEY"),
        ({"S2S_SECRETS_KEY": None}, "S2S_SECRETS_KEY"),
        ({"UNIFIED_SYSTEM_ACCESS": "maybe"}, "True or False"),
        ({"MANAGEMENT_PORT": "x"}, "port"),
    ],
)
def test_wrong_settings_stop_the_start(tmp_path, changes, message):
    with pytest.raises(StoreError, match=message):
        _start(tmp_path, **changes)


def test_a_broken_models_file_leaves_no_database(tmp_path):
    env = _env(tmp_path)
    (tmp_path / "models.yaml").write_text(FILE.replace("tts: omni", "tts: nothing"), encoding="utf-8")
    with pytest.raises(ModelsFileError):
        prepare(env, None)
    assert not is_set_up(str(tmp_path / "data" / "s2s.db"))


def test_no_secret_is_readable_in_the_database(tmp_path, store):
    stored = b"".join(p.read_bytes() for p in (tmp_path / "data").iterdir())
    for secret in (SECRET, OTHER, "k-stt", "k-skylar", "k-mini", SECRETS):
        assert secret.encode() not in stored
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / "data" / "s2s.db").stat().st_mode) == 0o600


def test_a_lost_secrets_key(tmp_path, monkeypatch, capsys):
    _start(tmp_path).close()
    with pytest.raises(StoreError, match="reset-api-keys"):
        _start(tmp_path, S2S_SECRETS_KEY="another-" * 5)
    monkeypatch.setenv("S2S_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("S2S_SECRETS_KEY", "another-" * 5)
    command.main(["reset-api-keys"])
    assert "skylar" in capsys.readouterr().out
    store = _start(tmp_path, S2S_SECRETS_KEY="another-" * 5)
    assert store.snapshot().authenticate(SECRET)
    store.close()


# ── The API ──────────────────────────────────────────────────────────


def test_every_address_needs_the_key_and_a_person(api):
    assert api.get("health", headers={"Authorization": ""}).json() == {"ok": True}
    for route in api.app.routes:
        path = route.path.removeprefix("/manage/v1/")
        if path == "health":
            continue
        for method in route.methods:
            for wrong in ("", "Bearer", "Bearer wrong", f"Basic {KEY}", f"Bearer {SECRET}"):
                assert api.request(method, path, headers={"Authorization": wrong}).status_code == 401, (method, path)
    assert _error(api.get("models", headers={"Acting-Person": "two words"})) == (400, "invalid", "Acting-Person")


def test_about_status_and_unknown_addresses(api):
    assert api.get("about").json()["part"] == "s2s"
    assert api.get("status").json() == {
        "ok": True,
        "checks": [{"name": "Sessions", "ok": True, "detail": "0 of 4 in use"}],
    }
    assert _error(api.get("nonsense")) == (404, "not_found", None)
    for kind in ("connections", "models", "keys"):
        assert _error(api.get(f"{kind}/x")) == _error(api.delete(f"{kind}/x")) == (404, "not_found", None)
        assert _error(api.post(kind, json=[1])) == (400, "invalid", None)


def test_a_new_model_from_nothing(tmp_path, base):  # noqa: F811
    store = _start(tmp_path, S2S_MODELS_FILE=None)
    assert store.snapshot().authenticate("") is None and store.snapshot().model_names == []
    ids = {}
    for role, spec in {
        "llm": {"type": "hermes", "url": "http://hermes/p/ana/v1", "api_key": "k-ana"},
        "stt": {"type": "openai-stt", "url": "http://stt"},
        "tts": {"type": "minimax", "api_key": "k-voice", "max_concurrent": 2},
    }.items():
        ids[role] = store.add("connection", {"name": role, **spec})[0]["id"]
    model, _ = store.add("model", {"name": "ana", "voice": "v", "owner": "p1", **ids})
    key, token = store.add("key", {"name": "Ana's  phone", "models": [model["id"]]})
    assert (key["name"], key["last_used"], len(token)) == ("Ana's phone", None, 43)
    snapshot = store.snapshot()
    assert snapshot.authenticate(token).choose(None) == "ana"
    assert snapshot.apply("ana", base).minimax_tts_handler_kwargs.api_key == "k-voice"
    store.close()


def test_secrets_never_come_back(api):
    made = api.post("keys", json={"name": "new", "models": [_find(api, "models", "home")["id"]]})
    assert made.status_code == 201
    text = "".join(api.get(kind).text for kind in ("connections", "models", "keys"))
    for secret in ("k-stt", "k-skylar", "k-mini", SECRET, made.json()["key"]):
        assert secret not in text
    assert _find(api, "connections", "mini")["has_api_key"] is True


def test_mistakes_name_the_field(api):
    ids = {i["name"]: i["id"] for kind in ("connections", "models") for i in api.get(kind).json()["items"]}
    tts = {"type": "openai-tts", "url": "http://x", "name": "x"}
    model = {"name": "x", "llm": ids["plain"], "stt": ids["whisper"], "tts": ids["omni"], "voice": "v"}
    for kind, body, field in [
        ("connections", {**tts, "name": "a b"}, "name"),
        ("connections", {**tts, "url": "ftp://x"}, "url"),
        ("connections", {**tts, "colour": "red"}, "colour"),
        ("connections", {**tts, "type": "carrier-pigeon"}, "type"),
        ("connections", {"name": "x"}, "type"),
        ("connections", {"name": "x", "type": "minimax"}, "api_key"),
        ("connections", {**tts, "owner": "a b"}, "owner"),
        ("models", {**model, "llm": "connection_x"}, "llm"),
        ("models", {**model, "llm": ids["omni"]}, "llm"),
        ("models", {**model, "tts": ids["eleven"], "speed": 2}, "speed"),
        ("keys", {"name": "x", "models": []}, "models"),
        ("keys", {"name": "x", "models": ["nope"]}, "models"),
        ("keys", {"name": "x", "models": [ids["home"]], "key": "chosen-by-me"}, "key"),
        ("keys", {"name": " ", "models": [ids["home"]]}, "name"),
    ]:
        assert _error(api.post(kind, json=body)) == (400, "invalid", field), body
    assert [len(api.get(k).json()["items"]) for k in ("connections", "models", "keys")] == [6, 3, 2]


def test_two_admins_and_lost_answers(api):
    home = _find(api, "models", "home")
    path = f"models/{home['id']}"
    assert _error(api.patch(path, json={"voice": "x"})) == (400, "invalid", "revision")
    changed = api.patch(path, json={"revision": 1, "voice": "sandi"}).json()
    assert changed == {**home, "voice": "sandi", "revision": 2}  # the other settings stay
    assert _error(api.patch(path, json={"revision": 1, "voice": "other"})) == (409, "changed", None)
    assert _error(api.patch(path, json={"revision": 2, "name": "skylar"})) == (409, "name_taken", None)
    again = {"name": "plain", "type": "openai-llm", "url": "http://llm", "model": "m"}
    assert _error(api.post("connections", json=again)) == (409, "name_taken", None)


def test_a_saved_api_key_cant_be_sent_elsewhere(api, store, base):  # noqa: F811
    omni = _find(api, "connections", "omni")
    path = f"connections/{omni['id']}"
    assert _error(api.patch(path, json={"revision": 1, "url": "http://evil"})) == (400, "invalid", "api_key")
    assert _error(api.patch(path, json={"revision": 1, "type": "minimax"})) == (400, "invalid", "type")
    assert api.patch(path, json={"revision": 1, "timeout_s": 5}).json()["has_api_key"] is True
    kwargs = store.snapshot().apply("home", base).remote_openai_tts_handler_kwargs
    assert (kwargs.api_key, kwargs.timeout) == ("k-omni", 5)
    moved = api.patch(path, json={"revision": 2, "url": "http://new", "api_key": None}).json()
    assert (moved["url"], moved["has_api_key"]) == ("http://new", False)
    hermes = _find(api, "connections", "skylar")  # can't work without one
    refused = api.patch(f"connections/{hermes['id']}", json={"revision": 1, "api_key": None})
    assert _error(refused) == (400, "invalid", "api_key")


def test_nothing_in_use_can_be_removed(api):
    whisper, home = _find(api, "connections", "whisper"), _find(api, "models", "home")
    refused = api.delete(f"connections/{whisper['id']}")
    assert _error(refused) == (409, "in_use", None)
    assert refused.json()["error"]["message"] == "Used by home, loud and skylar."
    assert _error(api.delete(f"models/{home['id']}")) == (409, "in_use", None)
    loud = _find(api, "models", "loud")
    assert api.delete(f"models/{loud['id']}").status_code == 200
    assert api.delete(f"connections/{_find(api, 'connections', 'eleven')['id']}").status_code == 200


def test_replacing_and_revoking_keys(api, store):
    pixel = _find(api, "keys", "pixel")
    new = api.post(f"keys/{pixel['id']}/replace").json()["key"]
    assert store.snapshot().authenticate(SECRET) is None
    assert store.snapshot().authenticate(new).name == "pixel"
    api.delete(f"keys/{pixel['id']}")
    assert store.snapshot().authenticate(new) is None and store.snapshot().authenticate(OTHER)


def test_blocking_and_deleting_people(api, store):
    pixel, home = _find(api, "keys", "pixel"), _find(api, "models", "home")
    api.patch(f"keys/{pixel['id']}", json={"revision": 1, "owner": "kim"})
    for blocked in (True, True, False):  # repeating does no harm
        assert api.put("people/kim", json={"blocked": blocked}).status_code == 200
        assert (store.snapshot().authenticate(SECRET) is None) == blocked
        assert store.snapshot().authenticate(OTHER)
    assert _error(api.put("people/kim", json={"blocked": "yes"})) == (400, "invalid", "blocked")
    api.patch(f"models/{home['id']}", json={"revision": 1, "owner": "kim"})
    assert _error(api.delete("people/kim")) == (409, "in_use", None)  # the kitchen speaker uses it
    api.patch(f"models/{home['id']}", json={"revision": 2, "owner": None})
    for _ in range(2):
        assert api.delete("people/kim").status_code == 200
    assert [k["name"] for k in api.get("keys").json()["items"]] == ["kitchen"]


def test_a_failed_change_changes_nothing(store, monkeypatch):
    before, rows = store.snapshot(), store.listing("model")
    monkeypatch.setattr(store, "_build", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        store.change("model", rows[0]["id"], {"revision": 1, "voice": "x"})
    assert store.snapshot() is before and store.listing("model") == rows


def test_changes_at_the_same_time(api):
    """Many admins add keys at once: all are kept, and each key opens only its own."""
    home = _find(api, "models", "home")["id"]
    made = []

    def add(n):
        made.append(api.post("keys", json={"name": f"device {n}", "models": [home]}).json())

    threads = [threading.Thread(target=add, args=(n,)) for n in range(20)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert len({m["key"] for m in made}) == 20 and len(api.get("keys").json()["items"]) == 22


def test_a_limit_survives_changes_elsewhere(store, base):  # noqa: F811
    def limiter():
        return store.snapshot().apply("home", base).remote_openai_tts_handler_kwargs.limiter

    first = limiter()
    omni = next(c for c in store.listing("connection") if c["name"] == "omni")
    store.add("key", {"name": "x", "models": [store.listing("model")[0]["id"]]})
    store.change("connection", omni["id"], {"revision": 1, "name": "renamed"})
    assert limiter() is first
    store.change("connection", omni["id"], {"revision": 2, "max_concurrent": 5})
    assert limiter().limit == 5


def test_commands_reach_the_running_server(tmp_path, store, monkeypatch, capsys):
    monkeypatch.setenv("S2S_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("S2S_SECRETS_KEY", SECRETS)
    command.main(["keys"])
    listed = capsys.readouterr().out
    assert "pixel" in listed and SECRET not in listed
    command.main(["revoke", next(line.split()[0] for line in listed.splitlines() if "pixel" in line)])
    assert store.snapshot().authenticate(SECRET) is None  # without a restart
    with pytest.raises(SystemExit):
        command.main(["revoke", "nope"])


def test_a_newer_database_is_refused(tmp_path):
    _start(tmp_path).close()
    db = sqlite3.connect(tmp_path / "data" / "s2s.db")
    db.execute("PRAGMA user_version=99")
    db.close()
    with pytest.raises(StoreError, match="newer"):
        Store(str(tmp_path / "data" / "s2s.db"), SECRETS)


def test_quiet_means_nobody_is_speaking():
    service = RealtimeService()
    sid = service.register()
    st = service._state(sid)
    st.last_spoken_at -= 60
    assert service.quiet_for(sid) >= 60
    service.dispatch_pipeline_event(sid, SpeechStartedEvent())
    st.last_spoken_at -= 60  # a long story
    assert service.quiet_for(sid) == 0
    service.dispatch_pipeline_event(sid, SpeechStoppedEvent())
    assert service.quiet_for(sid) < 1
    st.last_spoken_at -= 60
    st.in_response = True
    assert service.quiet_for(sid) == 0
    st.in_response = False
    assert service.quiet_for(sid) < 1  # counts from the end of the reply


# ── Open conversations, through the real server ──────────────────────


class Console:
    def __init__(self, r):
        host, port = r.factory.management.address
        headers = {"Authorization": f"Bearer {KEY}", "Acting-Person": "admin-1"}
        self.http = httpx.Client(base_url=f"http://{host}:{port}/manage/v1/", headers=headers, timeout=20)
        deadline = time.monotonic() + 10
        while True:
            try:
                self.http.get("health")
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline
                time.sleep(0.05)

    def find(self, kind, name):
        return next(i for i in self.http.get(kind).json()["items"] if i["name"] == name)


async def _connect(r, model):
    ws = await websockets.connect(
        r.url, additional_headers={"Authorization": f"Bearer {stress.device_key(model)}"}, open_timeout=20
    )
    assert json.loads(await ws.recv())["type"] == "session.created"
    return ws


async def _closed(ws, within):
    try:
        async with asyncio.timeout(within):
            while True:
                await ws.recv()
    except websockets.ConnectionClosed:
        return ws.close_code
    except TimeoutError:
        return None


@pytest.mark.skipif(sys.version_info < (3, 11), reason="asyncio.timeout")
def test_changes_during_conversations(rig, monkeypatch):  # noqa: F811
    monkeypatch.setattr(websocket_router, "QUIET_BEFORE_CHANGE_S", 1.5)
    r = rig(managed=KEY)
    console = Console(r)

    async def scenario():
        alpha, beta, gamma = [await _connect(r, m) for m in ("alpha", "beta", "gamma")]
        roster = (await asyncio.to_thread(console.http.get, "sessions")).json()["items"]
        assert sorted(s["device"] for s in roster) == ["device-alpha", "device-beta", "device-gamma"]
        assert console.find("keys", "device-alpha")["last_used"]

        # Revoked: gone at once, and can't come back.
        console.http.delete(f"keys/{console.find('keys', 'device-alpha')['id']}")
        assert await _closed(alpha, 3) == 4001
        with pytest.raises((websockets.ConnectionClosed, AssertionError)):
            await _connect(r, "alpha")

        # Changed: goes on while someone speaks, and ends once it's quiet.
        (sid,) = [s["id"] for s in roster if s["device"] == "device-beta"]
        session = r.service._state(sid)
        session.user_speaking, session.last_spoken_at = True, time.time()
        model = console.find("models", "beta")
        assert console.http.patch(f"models/{model['id']}", json={"revision": 1, "voice": "new"}).status_code == 200
        assert await _closed(beta, 3) is None
        session.user_speaking = False
        assert await _closed(beta, 3) == 1012

        # Ended by hand.
        (sid,) = [s["id"] for s in roster if s["device"] == "device-gamma"]
        assert await _closed(gamma, 0.5) is None  # untouched by all that
        assert console.http.delete(f"sessions/{sid}").status_code == 200
        assert await _closed(gamma, 3) == 1000
        again = await _connect(r, "beta")
        await again.close()

    asyncio.run(scenario())


def test_trying_services(rig):  # noqa: F811
    r = rig(managed=KEY)
    console = Console(r)
    beta = console.find("models", "beta")

    def test(path, **body):
        return console.http.post(f"{path}/test", json=body).json()

    result = test(f"models/{beta['id']}")
    assert result["ok"] and result["stt"]["detail"].startswith("Heard:"), result
    voice, llm = beta["tts"], beta["llm"]
    assert test(f"connections/{voice}")["ok"] and test(f"connections/{llm}")["ok"]
    r.fakes.down |= {"beta/tts", "beta/llm"}
    result = test(f"models/{beta['id']}")
    assert (result["ok"], result["llm"]["ok"], result["tts"]["ok"], result["stt"]["ok"]) == (False, False, False, True)
    assert "50" in result["llm"]["detail"] and "50" in result["tts"]["detail"], result
    assert "key-beta" not in json.dumps(result)


def test_callers_never_mix_while_an_admin_keeps_changing_things(rig):  # noqa: F811
    r = rig(managed=KEY)
    console = Console(r)
    done = threading.Event()
    changes = []

    def admin():
        n = 0
        while not done.is_set():
            n += 1
            extra = console.http.post(
                "keys", json={"name": f"extra {n}", "models": [console.find("models", "beta")["id"]]}
            )
            limit = console.find("connections", "alpha-llm")
            changed = console.http.patch(
                f"connections/{limit['id']}", json={"revision": limit["revision"], "max_concurrent": 20 + n % 2}
            )
            changes.append((extra.status_code, changed.status_code))
            console.http.delete(f"keys/{extra.json()['id']}")

    thread = threading.Thread(target=admin)
    thread.start()
    try:
        out = asyncio.run(stress.run_callers(r.url, 6, 8, interrupts=0.4))
    finally:
        done.set()
        thread.join()
    assert out.problems + r.fakes.problems == []
    assert out.answered >= 6 and len(changes) > 10 and set(changes) == {(201, 200)}


def test_mistakes_are_put_in_plain_words(store):
    """The console shows them to people as they are."""
    from speech_to_speech.management.store import CONNECTION
    from speech_to_speech.model_catalog import Problem

    good = {"type": "openai-stt", "url": "http://x"}
    for fields, field, message in (
        ({**good, "colour": "red"}, "colour", "There's no such setting, or it can't be changed."),
        ({"type": "openai-stt"}, "url", "This is needed."),
        ({**good, "url": 5}, "url", "Input should be a valid string"),
    ):
        with pytest.raises(Problem) as wrong:
            store._checked(CONNECTION, fields)
        assert (wrong.value.field, wrong.value.message) == (field, message)
