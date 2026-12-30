"""The models file: what is accepted, who gets which model, and which key goes where."""

import json
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from speech_to_speech import s2s_pipeline
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.model_catalog import ModelsFileError, load_catalog
from speech_to_speech.pipeline.messages import SpeakerCorrection, SpeakerLabel, SpeakerSpan, TTSInput
from speech_to_speech.speaker_id.allowed_speakers import AllowedSpeakers
from speech_to_speech.TTS.remote_openai_tts_handler import RemoteOpenAITTSHandler
from tests.openai_realtime.conftest import IndependentSessionStubFactory

SECRET = "secret-0123456789-0123456789"
OTHER = "other-0123456789-0123456789"
FILE = f"""
connections:
  whisper: {{type: openai-stt, url: "http://stt/v1", api_key: k-stt}}
  skylar: {{type: hermes, url: "http://hermes/p/skylar/v1", api_key: k-skylar}}
  plain: {{type: openai-llm, url: "http://llm/v1", model: qwen}}
  omni: {{type: openai-tts, url: "http://omni:8008", api_key: k-omni, max_concurrent: 2, max_wait_s: 3}}
  mini: {{type: minimax, api_key: k-mini, timeout_s: 7}}
  eleven: {{type: elevenlabs, api_key: k-eleven}}
models:
  skylar: {{llm: skylar, stt: whisper, tts: mini, voice: minnie, speakers: [Ana, spk_7]}}
  home: {{llm: plain, stt: whisper, tts: omni, voice: stephen, speed: 1.1, stream_batch_sentences: 1}}
  loud: {{llm: skylar, stt: whisper, tts: eleven, voice: v1, speakers: all}}
keys:
  - {{name: pixel, key: {SECRET}, models: [skylar, home]}}
  - {{name: kitchen, key: {OTHER}, models: [home]}}
"""


def _load(tmp_path, text=FILE, server_key=None):
    path = tmp_path / "models.yaml"
    path.write_text(text, encoding="utf-8")
    return load_catalog(str(path), server_key)


@pytest.fixture
def base(monkeypatch):
    for name in ("MINIMAX_API_KEY", "ELEVENLABS_API_KEY", "TTS_OPENAI_API_KEY", "STT_OPENAI_API_KEY"):
        monkeypatch.setenv(name, "from-env")
    monkeypatch.setenv("MINIMAX_GROUP_ID", "from-env")
    monkeypatch.setattr("sys.argv", ["s2s", "--responses_api_api_key", "from-env", "--tts", "minimax"])
    args = s2s_pipeline.parse_arguments()
    s2s_pipeline.prepare_all_args(
        args.module_kwargs,
        args.responses_api_language_model_handler_kwargs,
        args.remote_openai_stt_handler_kwargs,
        args.remote_openai_tts_handler_kwargs,
        args.elevenlabs_tts_handler_kwargs,
        args.minimax_tts_handler_kwargs,
    )
    return args


def test_no_file_means_one_model_as_before():
    assert load_catalog(None) is None
    assert load_catalog("") is None


def test_each_model_gets_its_own_services(tmp_path, base):
    catalog = _load(tmp_path)
    sky, home, loud = (catalog.apply(n, base) for n in ("skylar", "home", "loud"))

    llm = sky.responses_api_language_model_handler_kwargs
    assert (llm.base_url, llm.api_key, llm.backend_hermes) == ("http://hermes/p/skylar/v1", "k-skylar", True)
    tts = sky.minimax_tts_handler_kwargs
    assert (sky.module_kwargs.tts, tts.api_key, tts.voice_id, tts.timeout) == ("minimax", "k-mini", "minnie", 7)

    llm = home.responses_api_language_model_handler_kwargs
    assert (llm.model_name, llm.backend_hermes, llm.stream_batch_sentences) == ("qwen", False, 1)
    tts = home.remote_openai_tts_handler_kwargs
    assert (home.module_kwargs.tts, tts.base_url, tts.api_key) == ("openai-remote", "http://omni:8008", "k-omni")
    assert (tts.voice, tts.speed, tts.path) == ("stephen", 1.1, "/v1/audio/speech")
    assert home.remote_openai_stt_handler_kwargs.base_url == "http://stt"  # the handler adds /v1
    assert loud.elevenlabs_tts_handler_kwargs.api_key == "k-eleven"
    # The server's own settings are untouched.
    assert base.module_kwargs.tts == "minimax"
    assert base.minimax_tts_handler_kwargs.api_key == "from-env"


def test_nothing_is_borrowed_from_the_environment(tmp_path, base):
    catalog = _load(tmp_path)
    assert catalog.apply("home", base).responses_api_language_model_handler_kwargs.api_key == "sk-unused"
    assert catalog.apply("skylar", base).minimax_tts_handler_kwargs.group_id == ""


def test_models_share_a_connections_limit(tmp_path, base):
    catalog = _load(tmp_path)
    first = catalog.apply("home", base).remote_openai_tts_handler_kwargs.limiter
    assert first is catalog.apply("home", base).remote_openai_tts_handler_kwargs.limiter
    assert (first.limit, first.wait_s) == (2, 3)
    assert first is not catalog.apply("home", base).remote_openai_stt_handler_kwargs.limiter


def test_each_llm_is_warmed_once(tmp_path):
    assert sorted(_load(tmp_path).one_model_per_llm()) == ["home", "skylar"]


def test_variables_come_from_the_environment(tmp_path, monkeypatch, base):
    monkeypatch.setenv("OMNI_KEY", "from-dotenv")
    catalog = _load(tmp_path, FILE.replace("k-omni", '"${OMNI_KEY}"'))
    assert catalog.apply("home", base).remote_openai_tts_handler_kwargs.api_key == "from-dotenv"


@pytest.mark.parametrize(
    "old,new,message",
    [
        ("tts: omni", "tts: whisper", "models.home.tts: 'whisper' is a openai-stt connection"),
        ("tts: omni", "tts: nope", "there is no connection 'nope'"),
        ("models: [home]", "models: [garden]", "'garden', which doesn't exist"),
        ("models: [home]", "models: []", "keys.1.models"),
        ("voice: stephen", "voices: stephen", "models.home.voice"),
        (OTHER, SECRET, "already in use"),
        (OTHER, "short-secret", "shorter than"),
        ("name: kitchen", "name: pixel", "appears twice"),
        ("  home: {llm", "  skylar: {llm", "'skylar' appears twice"),
        ("k-mini", '""', "minimax needs an api_key"),
        ("voice: v1", "voice: v1, speed: 1.2", "not supported with elevenlabs"),
        ("k-omni", '"${NOT_SET_ANYWHERE}"', "${NOT_SET_ANYWHERE} is not set"),
        ("  home: {llm", "  my home: {llm", "models.my home"),
        (f"key: {OTHER}", f"key: [{OTHER}", "not valid YAML"),
        ('"http://omni:8008"', "omni:8008", "connections.omni"),
    ],
)
def test_mistakes_stop_the_start_without_showing_keys(tmp_path, old, new, message):
    assert old in FILE
    with pytest.raises(ModelsFileError) as err:
        _load(tmp_path, FILE.replace(old, new))
    assert message in str(err.value)
    assert not any(k in str(err.value) for k in (SECRET, OTHER, "short-secret", "k-omni", "k-mini"))


def test_the_example_file_works():
    example = Path(__file__).resolve().parents[1] / "models.example.yaml"
    assert load_catalog(str(example)).model_names == ["anna", "home"]


def test_missing_file_stops_the_start(tmp_path):
    with pytest.raises(ModelsFileError, match="can't read"):
        load_catalog(str(tmp_path / "nope.yaml"))


def test_server_key_cannot_double_as_device_key(tmp_path):
    with pytest.raises(ModelsFileError, match="already in use"):
        _load(tmp_path, server_key=SECRET)


# ── Connecting ───────────────────────────────────────────────────────


class Factory(IndependentSessionStubFactory):
    def __init__(self):
        super().__init__()
        self.asked = []

    def build_session_pipeline(self, session_id, model_name=None):
        self.asked.append(model_name)
        return super().build_session_pipeline(session_id)


def _connect(tmp_path, key, query="", server_key=None):
    factory = Factory()
    app = create_app(
        RealtimeService(), factory, Event(), server_api_key=server_key, catalog=_load(tmp_path, server_key=server_key)
    )
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with TestClient(app) as client:
        with client.websocket_connect(f"/v1/realtime{query}", headers=headers) as ws:
            first = ws.receive_json()
            if first["type"] == "session.created":
                ws.send_json({"type": "session.update", "session": {"type": "realtime", "model": "home"}})
                first["updated"] = ws.receive_json()
                bearer = {"Authorization": f"Bearer {server_key}"}
                first["roster"] = client.get("/v1/sessions", headers=bearer)
                first["roster_for_device"] = client.get("/v1/sessions", headers=headers)
            return first, factory.asked


def test_device_gets_the_model_it_names(tmp_path):
    first, asked = _connect(tmp_path, SECRET, "?model=home")
    assert asked == ["home"] and first["session"]["model"] == "home"


def test_first_model_when_none_is_named_and_no_switch_during_a_call(tmp_path):
    first, asked = _connect(tmp_path, SECRET, server_key="legacy")
    assert asked == ["skylar"]
    assert first["updated"]["session"]["model"] == "skylar"  # it asked for home
    (entry,) = first["roster"].json()["sessions"]
    assert (entry["device"], entry["model"]) == ("pixel", "skylar")


def test_device_keys_do_not_open_the_status_pages(tmp_path):
    for server_key in (None, "legacy"):
        first, _ = _connect(tmp_path, SECRET, server_key=server_key)
        assert first["roster_for_device"].status_code == 401


@pytest.mark.parametrize("name", ["skylar", "nonsense"])
def test_forbidden_and_unknown_models_get_the_same_refusal(tmp_path, name):
    first, asked = _connect(tmp_path, OTHER, f"?model={name}")
    assert first["error"]["type"] == "model_not_found" and name not in first["error"]["message"]
    assert asked == []


@pytest.mark.parametrize("key", [None, "wrong", ""])
def test_a_key_is_required_even_without_server_key(tmp_path, key):
    with pytest.raises(WebSocketDisconnect) as err:
        _connect(tmp_path, key)
    assert err.value.code == 4001


def test_server_key_keeps_the_environments_model(tmp_path):
    first, asked = _connect(tmp_path, "legacy", "?model=skylar", server_key="legacy")
    assert first["type"] == "session.created" and asked == [None]


# ── Speaker names ────────────────────────────────────────────────────


def _known(name, sid="spk_1"):
    return SpeakerLabel(decision="known", name=name, speaker_id=sid, score=0.9, runner_up_score=0.2)


def test_only_listed_names_reach_the_model(tmp_path):
    client = MagicMock()
    catalog = _load(tmp_path)
    limited = catalog.limit_speakers("skylar", client)
    client.identify.side_effect = [_known("ana"), _known("Bo", "spk_7"), _known("Cleo", "spk_9")]
    assert [limited.identify(b"").name for _ in range(2)] == ["ana", "Bo"]
    assert limited.identify(b"") == SpeakerLabel(decision="unknown")
    assert catalog.limit_speakers("home", client) is None  # nobody listed: never asked
    assert catalog.limit_speakers("loud", client) is client


def test_hidden_people_stay_apart_in_corrections():
    spans = [
        SpeakerSpan(start=i, end=i + 1, decision="known", name=n, speaker_id=n, label=n) for i, n in enumerate("ABCB")
    ]
    client = MagicMock()
    client.diarize.return_value = SpeakerCorrection(item_id="i", segments=spans)
    result = AllowedSpeakers(client, ["A"]).diarize(b"", item_id="i")
    assert [s.label for s in result.segments] == ["A", "unknown 1", "unknown 2", "unknown 1"]
    assert not any(n in json.dumps([s.model_dump() for s in result.segments[1:]]) for n in ('"B"', '"C"'))


# ── OpenAI's own speech endpoint ─────────────────────────────────────


@pytest.mark.parametrize(
    "path,sent_format,samples",
    [("/v1/audio/speech", "pcm", 3200), ("/v1/audio/speech/stream", None, 4800)],
)
def test_standard_speech_endpoint_is_raw_24k(path, sent_format, samples):
    h = RemoteOpenAITTSHandler(
        Event(), Queue(), Queue(), setup_args=(Event(),), setup_kwargs={"base_url": "http://omni", "path": path}
    )
    response = MagicMock(headers={})
    response.iter_bytes.return_value = [np.ones(4800, np.int16).tobytes()]
    response.__enter__ = MagicMock(return_value=response)
    response.__exit__ = MagicMock(return_value=False)
    with patch.object(h._client, "stream", return_value=response) as stream:
        audio = list(h.process(TTSInput(text="Hi.", language_code="en")))
    assert stream.call_args.args[1] == f"http://omni{path}"
    assert stream.call_args.kwargs["json"].get("response_format") == sent_format
    assert abs(sum(a.size for a in audio) - samples) < 320
