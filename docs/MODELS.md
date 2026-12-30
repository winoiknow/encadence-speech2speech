# Several models on one server

One s2s server can offer several *models*, each with its own LLM, speech-to-text, voice and
history. Devices choose one by name, and each device has its own key. This is optional: without
a models file, everything works as before with the one model from `.env`.

## Set it up

1. Copy the example into a `config` folder next to `docker-compose.yml`:

   ```bash
   mkdir -p config && cp models.example.yaml config/models.yaml && chmod 600 config/models.yaml
   ```

2. Fill in your services, models and keys. Make each key with `openssl rand -hex 32`.
3. In `docker-compose.yml`, uncomment the `./config` line under `volumes:` of `s2s-remote`.
4. In `.env`, set `S2S_MODELS_FILE=/config/models.yaml`, and `S2S_MAX_SESSIONS` to at least the
   number of devices that stay connected. A speaker that keeps a connection ready counts all day.
5. Restart: `docker compose up -d`. The log shows `Models file /config/models.yaml: …`.
6. On each device, enter its key, and the model's name as the model.

The file is read at start, so restart after a change. If anything in it is wrong, s2s doesn't
start, and the log says where the mistake is. Keys are never shown.

To change models and keys without a restart, see [MANAGEMENT.md](MANAGEMENT.md).

## Connections

| Type | For | Needs | Optional |
|---|---|---|---|
| `openai-stt` | speech to text | `url` | `api_key`, `model` (`whisper-1`), `language` (`en`) |
| `hermes` | LLM, history kept by Hermes | `url`, `api_key` | `model` (`hermes-agent`) |
| `openai-llm` | any LLM with `/v1/responses` | `url`, `model` | `api_key` |
| `openai-tts` | any OpenAI-compatible voice server | `url` | `api_key`, `model` (`tts-1`), `path`, `sample_rate` |
| `minimax` | MiniMax voices | `api_key` | `url`, `model`, `group_id` |
| `elevenlabs` | ElevenLabs voices | `api_key` | `url`, `model`, `output_format` |

All of them also take:

- `max_concurrent`: how many requests may run at once. 0, the default, means no limit. The limit is
  shared by every model that uses the connection.
- `max_wait_s`: how long a turn waits for its turn, 10 by default. After that the LLM and
  speech-to-text answer with a short apology; a sentence the voice server has no room for stays silent.
- `timeout_s`: how long to wait for an answer.
- `public_only`: `true` refuses addresses in the local network and anything without encryption. It's for services
  whose address was entered by someone who isn't an admin. s2s checks it each time it connects. Default: `false`.

`openai-tts` calls `/v1/audio/speech` and expects raw 24 kHz audio, like OpenAI. If your server
streams from another address, set `path: /v1/audio/speech/stream`; there the default is 16 kHz.

A value such as `"${MINIMAX_API_KEY}"` (with the quotes) is read from the container's environment.
Settings that aren't in the file never fall back to `.env`, so a key can't reach the wrong service.

## Models

| Setting | Meaning |
|---|---|
| `llm`, `stt`, `tts` | names of connections |
| `voice` | the voice to ask for |
| `speed` | 1.0 is normal; not available with ElevenLabs |
| `speakers` | with speaker-id on: the names this LLM may be told, `all`, or nobody (default) |
| `stream_batch_sentences` | overrides `STREAM_BATCH_SENTENCES` |

Someone who isn't listed under `speakers` is reported as unknown, without a name or score. If nobody
is listed, speaker-id isn't asked at all.

Two people who use the same Hermes profile share its memory. Give each person their own.

## Keys

- A device that names no model gets the first one in its list.
- A model it may not use is refused with `model_not_found`, the same as one that doesn't exist.
- The model can't change during a call.
- `SERVER_API_KEY` keeps working. It always gets the model from `.env`, whatever name is sent, and it
  is the only key that opens `/v1/sessions` and `/v1/usage`. Leave it empty if you don't need it.
- With a models file, connecting always needs a key.

## Check that callers stay apart

`scripts/stress_sessions.py` starts stand-in services and its own server, and lets simulated callers
talk, interrupt and hang up. Each caller's voice and each reply carry marks, so anything that reaches
the wrong caller, model or service is reported. It contacts no real service.

```bash
python scripts/stress_sessions.py --wav speech.wav --levels 1,2,4,8,16
```
