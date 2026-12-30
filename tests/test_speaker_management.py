"""speaker-id's management API: owners, names, blocking, consent and deleting for good."""

import io
import sqlite3
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

for needed in ("authlib", "itsdangerous", "multipart", "soundfile", "scipy"):
    pytest.importorskip(needed)

import httpx  # noqa: E402
import soundfile  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speaker-id"))

from app import auth, mailer, main, recordings  # noqa: E402
from app.store import SqliteNumpyStore  # noqa: E402

KEY = "m" * 32
TOKEN = "local-admin"


class ToneModel:
    """Tells voices apart by their pitch: 200 Hz, 400 Hz, … are different people."""

    model_id, dim, device, default_threshold = "tones", 192, "cpu", 0.5

    def warmup(self):
        pass

    def embed(self, audio):
        pitch = np.argmax(np.abs(np.fft.rfft(audio))) * 16000 / len(audio)
        v = np.full(self.dim, 0.001, np.float32)
        v[round(pitch / 200)] = 1
        return v / np.linalg.norm(v)


def clip(who, seconds=3.0, level=0.3):
    t = np.arange(int(seconds * 16000)) / 16000
    out = io.BytesIO()
    soundfile.write(out, level * np.sin(2 * np.pi * 200 * who * t), 16000, format="WAV")
    return {"file": ("clip.wav", out.getvalue())}


@pytest.fixture
def service(tmp_path, monkeypatch):
    """The real service with both ports, started and stopped as in the container."""

    def start(unified=True, **env):
        for name, value in {"MANAGEMENT_API_KEY": KEY, "MANAGEMENT_PORT": "0", **env}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(main, "STORE_PATH", str(tmp_path / "speakers.db"))
        monkeypatch.setattr(main, "make_embedder", lambda *a, **k: ToneModel())
        monkeypatch.setattr(main, "SIMILARITY_THRESHOLD", 0.5)
        monkeypatch.setattr(main, "PUBLIC_BASE_URL", "https://voices.test")
        config = auth.AuthConfig(
            oidc_enabled=True, local_admin_token=TOKEN, session_secret="x", unified=unified, service_api_key="service"
        )
        monkeypatch.setattr(auth, "_config", config)
        return TestClient(main.app, headers={"Authorization": "Bearer service"}, follow_redirects=False)

    return start


def console():
    host, port = main._state["management"]
    headers = {"Authorization": f"Bearer {KEY}", "Acting-Person": "admin-1"}
    return httpx.Client(base_url=f"http://{host}:{port}/manage/v1/", headers=headers, timeout=20)


def problem(response):
    error = response.json()["error"]
    return response.status_code, error["code"], error["field"]


def add(api, name, who=None, **more):
    made = api.post("voices", json={"name": name, "consent": {"given_by": "p1"}, **more})
    assert made.status_code == 201, made.text
    if who:
        assert api.post(f"voices/{made.json()['id']}/samples", files=clip(who)).status_code == 201
    return made.json()["id"]


def heard(site, who):
    answer = site.post("/v1/identify", files=clip(who)).json()
    return answer["decision"], answer["name"]


def test_closed_without_the_switch(service):
    with service(unified=False) as site:
        assert main._state["management"] is None
        assert site.get("/healthz").status_code == 200
        assert "Sign in with SSO" in site.get("/auth/login").text


@pytest.mark.parametrize("env", [{"MANAGEMENT_API_KEY": "short"}, {"MANAGEMENT_PORT": "x"}])
def test_wrong_settings_stop_the_start(service, env):
    with pytest.raises(RuntimeError, match="(?i)management"), service(**env):
        pass


def test_a_misspelled_switch_stops_the_start(monkeypatch):
    monkeypatch.setenv("UNIFIED_SYSTEM_ACCESS", "maybe")
    with pytest.raises(SystemExit, match="True or False"):
        auth.AuthConfig()


def test_every_address_needs_the_key_and_a_person(service):
    with service() as site, console() as api:
        voice = add(api, "Ann")
        assert api.get("health", headers={"Authorization": ""}).json() == {"ok": True}
        for method, path in [
            ("GET", "about"), ("GET", "status"), ("GET", "voices"), ("POST", "voices"), ("POST", "voices/test"),
            ("GET", f"voices/{voice}"), ("PATCH", f"voices/{voice}"), ("DELETE", f"voices/{voice}"),
            ("POST", f"voices/{voice}/samples"), ("GET", "invites"), ("POST", "invites"), ("DELETE", "invites/x"),
            ("PUT", "people/x"), ("DELETE", "people/x"), ("GET", "nonsense"),
        ]:  # fmt: skip
            for wrong in ("", "Bearer", "Bearer wrong", f"Basic {KEY}", "Bearer service", f"Bearer {TOKEN}"):
                refused = api.request(method, path, headers={"Authorization": wrong})
                assert problem(refused) == (401, "unauthorized", None), path
        assert problem(api.get("voices", headers={"Acting-Person": "a b"})) == (400, "invalid", "Acting-Person")
        # And this key opens nothing on the other port.
        headers = {"Authorization": f"Bearer {KEY}"}
        assert site.get("/v1/speakers", headers=headers).status_code == 401
        assert site.post("/v1/identify", files=clip(1), headers=headers).status_code == 401
        assert site.get("/manage/v1/voices", headers=headers).status_code == 404


def test_a_voice_from_consent_to_deletion(service):
    with service() as site, console() as api:
        assert api.get("about").json() == {
            "part": "speaker-id", "version": main.VERSION, "supports": ["voices", "invites", "people"]}  # fmt: skip
        made = api.post(
            "voices", json={"name": " Ann  B ", "language": "en", "owner": "p1", "consent": {"given_by": "p1"}}
        ).json()
        assert (made["name"], made["owner"], made["revision"], made["samples"]) == ("Ann B", "p1", 1, 0)
        assert made["consent"]["given_by"] == "p1" and made["consent"]["at"].endswith("Z")
        assert api.get("status").json()["ok"] is False  # no recordings yet
        path = f"voices/{made['id']}"
        added = api.post(path + "/samples", files=clip(1)).json()
        assert (added["samples"], added["seconds"]) == (1, 3.0) and api.get("status").json()["ok"] is True
        assert heard(site, 1) == ("known", "Ann B") and heard(site, 2) == ("unknown", None)
        tested = api.post("voices/test", files=clip(1)).json()
        assert (tested["decision"], tested["voice"], tested["name"]) == ("known", made["id"], "Ann B")

        changed = api.patch(path, json={"revision": 1, "name": "Ann"}).json()
        assert changed == {**made, "name": "Ann", "revision": 2, "samples": 1}
        assert heard(site, 1) == ("known", "Ann")
        assert problem(api.patch(path, json={"revision": 1, "name": "Other"})) == (409, "changed", None)
        assert api.delete(path).status_code == 200 and heard(site, 1) == ("unknown", None)
        for method, end in (("GET", ""), ("DELETE", ""), ("PATCH", ""), ("POST", "/samples")):
            sent = {"files": clip(1)} if end else {"json": {"revision": 1}} if method == "PATCH" else {}
            assert problem(api.request(method, path + end, **sent)) == (404, "not_found", None)


def test_mistakes_name_the_field_and_change_nothing(service):
    with service() as _, console() as api:
        voice, yes = add(api, "Ann"), {"given_by": "p1"}
        before = api.get("voices").json()
        for method, path, body, field in [
            ("POST", "voices", {"name": "x"}, "consent"), ("POST", "voices", {"name": "x", "consent": True}, "consent"),
            ("POST", "voices", {"name": "x", "consent": {"given_by": ""}}, "consent"),
            ("POST", "voices", {"consent": yes}, "name"), ("POST", "voices", {"name": "a\u202eb", "consent": yes}, "name"),
            ("POST", "voices", {"name": "x" * 65, "consent": yes}, "name"),
            ("POST", "voices", {"name": "x", "language": "e n", "consent": yes}, "language"),
            ("POST", "voices", {"name": "x", "owner": 5, "consent": yes}, "owner"),
            ("POST", "voices", {"name": "x", "consent": yes, "id": "mine"}, "id"),
            ("PATCH", f"voices/{voice}", {"name": "x"}, "revision"), ("PATCH", f"voices/{voice}", {"revision": 1, "name": None}, "name"),
            ("PATCH", f"voices/{voice}", {"revision": 1, "consent": yes}, "consent"),
            ("POST", "invites", {"name": "x", "email": "nobody"}, "email"), ("POST", "invites", {"email": "a@b.c"}, "name"),
            ("POST", "invites", {"name": "x", "email": "a@b.c\r\nBcc: d@e.f"}, "email"),
            ("POST", "invites", {"voice": voice, "name": "x"}, "voice"),
            ("PUT", "people/x", {"blocked": 1}, "blocked"), ("POST", "voices", [1], None),
        ]:  # fmt: skip
            assert problem(api.request(method, path, json=body)) == (400, "invalid", field), body
        assert problem(api.post("voices", json={"name": "ANN", "consent": yes})) == (409, "name_taken", None)
        for files in (clip(1, seconds=0.5), clip(1, level=0.0001), clip(1, level=3), {"file": ("x", b"no audio")}):
            refused = api.post(f"voices/{voice}/samples", files=files)
            assert problem(refused) == (400, "invalid", "file") and refused.json()["error"]["message"]
        assert problem(api.post(f"voices/{voice}/samples")) == (400, "invalid", "file")
        assert problem(api.post("voices/test", files={"file": ("x", b"no audio")})) == (400, "invalid", "file")
        assert api.get("voices").json() == before


def test_a_blocked_voice_is_unknown_and_nobody_else_is_taken_for_it(service):
    with service() as site, console() as api:
        kim, _ = add(api, "Kim", 1, owner="kim"), add(api, "Sam", 2, owner="sam")
        # Sam's voice is also a bit like Kim's: enough to pass if Kim's just disappeared.
        near = np.zeros(192, np.float32)
        near[[1, 2]] = 0.6, 0.8
        main._state["store"].add_embedding(
            next(v["id"] for v in api.get("voices").json()["items"] if v["name"] == "Sam"), near
        )
        for blocked in (True, True, False):  # repeating does no harm
            assert api.put("people/kim", json={"blocked": blocked}).status_code == 200
            assert heard(site, 1) == (("unknown", None) if blocked else ("known", "Kim"))
            assert heard(site, 2) == ("known", "Sam")
            assert api.get(f"voices/{kim}").json()["blocked"] is blocked
            tested = api.post("voices/test", files=clip(1)).json()
            assert (tested["voice"] is None) is blocked and (tested["score"] == 0) is blocked
            spans = site.post("/v1/diarize", files=clip(1)).json()["segments"]
            assert [s["name"] for s in spans] == [None if blocked else "Kim"]


def test_deleting_a_person_deletes_their_voices_only(service, tmp_path):
    with service() as site, console() as api:
        add(api, "Kim", 1, owner="kim"), add(api, "Sam", 2, owner="sam")
        api.put("people/kim", json={"blocked": True})
        for _ in range(2):
            assert api.delete("people/kim").status_code == 200
        assert [v["name"] for v in api.get("voices").json()["items"]] == ["Sam"] and heard(site, 2) == ("known", "Sam")
        add(api, "Kim", 1, owner="kim")  # the block went with them
        assert heard(site, 1) == ("known", "Kim")


def test_deleted_voiceprints_leave_the_file(service, tmp_path):
    with service() as _, console() as api:
        voice = add(api, "Kim", 1)
        print_ = main._state["store"]._bank[1][0].tobytes()

        def stored():
            return any(print_ in p.read_bytes() for p in tmp_path.glob("speakers.db*"))

        assert stored()
        api.delete(f"voices/{voice}")
        assert not stored()


def test_recordings_go_with_the_voice(service, tmp_path, monkeypatch):
    folder = tmp_path / "rec"
    monkeypatch.setattr(recordings, "SAVE_AUDIO_DIR", str(folder))
    with service() as site, console() as api:
        kim, kims = add(api, "Kim", 1), add(api, "Kim-2", 2)
        assert heard(site, 1)[0] == heard(site, 2)[0] == "known" and heard(site, 3)[0] == "unknown"
        assert len(list(folder.iterdir())) == 5 and "kept" in api.get("status").text
        api.delete(f"voices/{kim}")
        left = sorted(p.name.split("_", 1)[1] for p in folder.iterdir())
        assert len(left) == 3 and sum(kims.replace("_", "-") in name for name in left) == 2
        # The old page does the same.
        assert site.delete(f"/v1/speakers/{kims}", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
        assert [p.name.split("_")[1] for p in folder.iterdir()] == ["turn"]  # the unknown one


def test_an_invitation(service, caplog, monkeypatch):
    caplog.set_level("INFO")
    with service() as site, console() as api:
        made = api.post("invites", json={"name": "Dana", "email": "dana@example.com"}).json()
        assert made["link"].startswith("https://voices.test/enroll/invite?token=") and made["email_sent"] is False
        token = made["link"].split("=")[1]
        assert token not in caplog.text and token not in api.get("invites").text
        assert [i["id"] for i in api.get("invites").json()["items"]] == [made["id"]]
        assert api.get(f"voices/{made['voice']}").json()["consent"] is None
        path = f"voices/{made['voice']}/samples"
        assert problem(api.post(path, files=clip(1))) == (400, "invalid", "consent")  # not on their behalf
        assert site.post(f"/v1/invite/{token}/samples", files=clip(1)).status_code == 403
        assert site.post(f"/v1/invite/{token}/consent").status_code == 200
        assert site.post(f"/v1/invite/{token}/samples", files=clip(1)).json()["samples"] == 1
        assert heard(site, 1) == ("known", "Dana") and api.get("invites").json()["items"][0]["samples_added"] == 1
        assert api.delete(f"invites/{made['id']}").status_code == 200
        assert problem(api.delete(f"invites/{made['id']}")) == (404, "not_found", None)
        assert site.get(f"/v1/invite/{token}").status_code == 410 and api.get("invites").json() == {"items": []}

        sent = []
        monkeypatch.setattr(mailer, "SMTP_HOST", "mail.test")
        monkeypatch.setattr(mailer, "send_invite_email", lambda *a: sent.append(a) or True)
        again = api.post("invites", json={"voice": made["voice"], "email": "dana@example.com"}).json()
        assert again["email_sent"] and sent[0][:2] == ("dana@example.com", again["link"]) and again["name"] == "Dana"
        monkeypatch.setattr(main, "PUBLIC_BASE_URL", "")
        assert "PUBLIC_BASE_URL" in api.post("invites", json={"name": "x"}).json()["error"]["message"]


def test_only_the_emergency_sign_in_works_beside_the_console(service, monkeypatch):
    signed_in = {"via": "oidc", "email": "a@b.c"}
    with service(unified=False) as site:
        # A sign-in from before the switch. The cookie survives a restart.
        monkeypatch.setattr("starlette.requests.Request.session", {"admin": signed_in}, raising=False)
        assert site.get("/v1/speakers").status_code == 200
    with service() as site:
        assert site.get("/v1/speakers").status_code == 401
        assert site.post("/v1/identify", files=clip(1), headers={"Authorization": ""}).status_code == 401
        assert site.get("/enroll").headers["location"] == "/auth/login"
        page = site.get("/auth/login").text
        assert "enCadence console" in page and "SSO" not in page and 'name="token"' in page
        assert site.get("/auth/oidc/login").status_code == site.get("/auth/oidc/callback").status_code == 404
        assert site.get("/v1/speakers", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
        auth._config.local_admin_token = ""  # without it the pages are closed, not open
        assert site.get("/v1/speakers").status_code == 401 and 'name="token"' not in site.get("/auth/login").text


def test_recognizing_while_voices_come_and_go(tmp_path):
    store = SqliteNumpyStore(str(tmp_path / "s.db"), 192, "tones")
    model, wrong, done = ToneModel(), [], threading.Event()
    prints = {n: np.eye(192, dtype=np.float32)[n] for n in range(12)}
    assert model.dim == 192
    fixed = store.add_speaker("Fixed", None)
    store.add_embedding(fixed, prints[11])

    def recognize():
        while not done.is_set():
            top = store.query(prints[11])[0]
            if (top.name, round(top.score, 3)) != ("Fixed", 1.0):
                wrong.append(top)

    threads = [threading.Thread(target=recognize) for _ in range(3)]
    [t.start() for t in threads]
    for _ in range(12):
        ids = [store.add_speaker(f"V{n}", None, speaker_id=f"a{n}") for n in range(4)]
        for n, i in enumerate(ids):
            store.add_embedding(i, prints[n])
        for i in ids:
            store.delete_speaker(i)
    done.set()
    [t.join() for t in threads]
    assert not wrong


def test_a_database_from_before_owners(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE speakers (speaker_id TEXT PRIMARY KEY, name TEXT, language TEXT, created TEXT, consent INTEGER DEFAULT 0, consent_ts TEXT);
        INSERT INTO speakers VALUES ('u1','Ann','en','2026-01-01T00:00:00Z',1,'2026-01-01T00:00:00Z');
    """)
    db.close()
    for _ in range(2):
        store = SqliteNumpyStore(path, 192, "tones")
        s = store.speaker("u1")
        assert (s.name, s.owner, s.revision, s.blocked, s.consent_ts, s.consent_by) == (
            "Ann", None, 1, False, "2026-01-01T00:00:00Z", None)  # fmt: skip
