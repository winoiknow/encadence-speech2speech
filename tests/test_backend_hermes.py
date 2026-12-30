"""BACKEND_HERMES: Hermes keeps the history, s2s sends only what is new."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import OpenAI, Stream
from openai.types.chat import ChatCompletionChunk
from openai.types.realtime import RealtimeSessionCreateRequest
from openai.types.responses import (
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_output_text import ResponseOutputText

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.chat import Chat, make_assistant_message, make_user_message
from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler, _backend_is_hermes
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import GenerateResponseRequest, LLMResponseChunk


def _chunk(text=None, **extra):
    choices = [{"index": 0, "delta": {"content": text}, "finish_reason": None}] if text is not None else None
    return ChatCompletionChunk.construct(
        id="c", created=0, model="m", object="chat.completion.chunk", choices=choices, **extra
    )


def _reply(text):
    return [_chunk(tool="web_search", status="running"), _chunk(text)]


def _responses_reply(text):
    delta = MagicMock(spec=ResponseTextDeltaEvent)
    delta.delta = text
    done = MagicMock(spec=ResponseOutputItemDoneEvent)
    done.item = ResponseOutputMessage(
        id="m1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )
    return [delta, done]


class Backend:
    """Records requests; each turn plays the next script (events, or an error to raise)."""

    def __init__(self, *turns):
        self.turns, self.calls = list(turns), []
        self.responses = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        stream = MagicMock(spec=Stream)
        stream.__iter__.return_value = iter(turn)
        return stream


def _handler(backend, hermes=True, scope=None):
    h = object.__new__(ResponsesApiModelHandler)
    h.model_name, h.stream, h.stream_batch_sentences = "m", True, 1
    h.request_timeout_s = h.request_timeout = 20.0
    h._extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    h.cancel_scope, h.enable_lang_prompt, h.compactor = scope, False, None
    h.backend_hermes, h.client = hermes, backend
    return h


def _config(size=10):
    return RuntimeConfig(
        chat=Chat(size), session=RealtimeSessionCreateRequest(type="realtime", instructions="Be brief.")
    )


def _say(handler, cfg, text=None):
    if text:
        cfg.chat.add_item(make_user_message(text))
    list(handler.process(GenerateResponseRequest(runtime_config=cfg)))


def _user(call):
    assert call["messages"][-1]["role"] == "user"
    return call["messages"][-1]["content"]


def test_hermes_sends_only_new_messages_in_one_session():
    backend = Backend(_reply("One."), _reply("Two."))
    h, cfg = _handler(backend), _config()
    _say(h, cfg, "first")
    _say(h, cfg, "second")
    assert [_user(c) for c in backend.calls] == ["first", "second"]
    assert {c["extra_headers"]["X-Hermes-Session-Id"] for c in backend.calls} == {cfg.chat.conversation_id}
    for call in backend.calls:
        assert [m["role"] for m in call["messages"]] == ["system", "user"]
        assert "Be brief." in call["messages"][0]["content"]
    assert [i.content[0].text for i in cfg.chat.buffer] == ["first", "One.", "second", "Two."]


def test_each_call_has_its_own_session():
    assert _config().chat.conversation_id != _config().chat.conversation_id


def test_turn_hermes_never_received_is_sent_again():
    backend = Backend(RuntimeError("down"), _reply("Ok."), _reply("Ok."))
    h, cfg = _handler(backend), _config()
    for text in ("lost", "next", "last"):
        _say(h, cfg, text)
    assert [_user(c) for c in backend.calls] == ["lost", "lost\nnext", "last"]


def test_interrupted_turn_is_not_sent_twice():
    scope = CancelScope()

    def interrupted():
        scope.cancel()
        yield _chunk("Never spoken.")

    backend = Backend(interrupted(), _reply("Ok."))
    h, cfg = _handler(backend, scope=scope), _config()
    _say(h, cfg, "cut off")
    _say(h, cfg, "next")
    assert _user(backend.calls[1]) == "next"


def test_replayed_conversation_reaches_hermes_once():
    backend = Backend(_reply("Ok."), _reply("Ok."))
    h, cfg = _handler(backend), _config()
    cfg.chat.add_item(make_user_message("old question"))
    cfg.chat.add_item(make_assistant_message("old answer"))
    _say(h, cfg, "new")
    _say(h, cfg, "newer")
    assert _user(backend.calls[0]) == (
        "Earlier in this conversation:\nUser: old question\nAssistant: old answer\n\nNow:\nnew"
    )
    assert _user(backend.calls[1]) == "newer"


def test_response_without_new_message_sends_the_instructions():
    backend = Backend(_reply("Hello."))
    _say(_handler(backend), _config())
    assert "Be brief." in _user(backend.calls[0])


def test_other_backends_get_the_full_history():
    backend = Backend(_responses_reply("One."), _responses_reply("Two."))
    h, cfg = _handler(backend, hermes=False), _config()
    _say(h, cfg, "first")
    _say(h, cfg, "second")
    call = backend.calls[1]
    assert [i["role"] for i in call["input"]] == ["system", "user", "assistant", "user"]
    assert "extra_headers" not in call


@pytest.mark.parametrize("value,expected", [("True", True), ("1", True), ("False", False), ("", False)])
def test_switch_values(monkeypatch, value, expected):
    monkeypatch.setenv("BACKEND_HERMES", value)
    assert _backend_is_hermes() is expected


def test_approval_requests_are_refused_and_the_turn_goes_on():
    """Sent as Hermes sends them: its own event, whose "choices" are the possible answers."""
    looked, refusals = [], []
    asked = {"event": "approval.request", "run_id": "run-1", "request_id": "r1", "command": "python"}
    asked["choices"] = ["once", "session", "always", "deny"]
    answer = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    answer["choices"] = [{"index": 0, "delta": {"content": "Four."}, "finish_reason": None}]
    sse = f"event: approval.request\ndata: {json.dumps(asked)}\n\ndata: {json.dumps(answer)}\n\ndata: [DONE]\n\n"

    def hermes(request):
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        if request.method == "GET":
            looked.append(request.url.path)
            pending = [{"kind": "approval", "prompt_id": "r1", "execution_generation": 3}]
            return httpx.Response(200, json={"pending_controls": pending if len(looked) > 1 else []})
        refusals.append((request.url.path, json.loads(request.content), request.headers["Authorization"]))
        return httpx.Response(200, json={})

    http = httpx.Client(transport=httpx.MockTransport(hermes))
    client = OpenAI(api_key="k", base_url="http://hermes/p/home/v1", http_client=http)
    cfg = _config()
    cfg.chat.add_item(make_user_message("What is two plus two?"))
    out = list(_handler(client).process(GenerateResponseRequest(runtime_config=cfg)))
    assert [o.text for o in out if isinstance(o, LLMResponseChunk)] == ["Four."]
    assert looked == ["/p/home/v1/runs/run-1"] * 2
    answer = {"choice": "deny", "request_id": "r1", "execution_generation": 3}
    assert refusals == [("/p/home/v1/runs/run-1/approval", answer, "Bearer k")]
