# Managing models and keys while s2s runs

With `UNIFIED_SYSTEM_ACCESS=True`, s2s keeps its models and device keys in a database and opens a
management API on port 8766. A management page can then add a model or revoke a key without a
restart. Without it, s2s works as before, with `.env` and the optional [models file](MODELS.md).

## Turn it on

1. In `.env`, set these. Make each key with `openssl rand -hex 32`:

   | Setting | Meaning |
   |---|---|
   | `UNIFIED_SYSTEM_ACCESS` | `True` |
   | `MANAGEMENT_API_KEY` | What the management page signs in with. It gives full control of s2s |
   | `S2S_SECRETS_KEY` | Encrypts the services' API keys in the database. **Back it up**, apart from the database |
   | `MANAGEMENT_BIND` | Host address for the port. Leave `127.0.0.1` if the page runs on this machine |

2. Restart: `docker compose up -d`. The log shows `Made the database …` and `Management API on …`.

If `S2S_MODELS_FILE` is set, its services, models and keys move into the database at that first start, and
devices keep working. After that the file isn't read any more, so delete it: it holds your keys in plain text.

Never publish port 8766, and don't let anything but the management page reach it. It uses plain HTTP, so from
another machine put an HTTPS reverse proxy in front of it that only your internal network can reach.

**Good to know**

- Connecting now always needs a key, even if you had neither `SERVER_API_KEY` nor a models file.
- `SERVER_API_KEY` stays in `.env` and still gets the model from `.env`.
- Setting `UNIFIED_SYSTEM_ACCESS` back to `False` only closes the API. The database stays in use, because the
  old file could bring back keys you have revoked since.

**Backup.** The database is in the `s2s_data` volume. Make a copy while s2s runs with:

```bash
docker compose exec s2s-remote python -c "import sqlite3; sqlite3.connect('/data/s2s.db').execute(\"VACUUM INTO '/data/backup.db'\")"
```

It writes `/data/backup.db`, and refuses if that file already exists.

## Without the management page

These work on the server. Put `docker compose exec s2s-remote` before each:

| Command | What it does |
|---|---|
| `python -m speech_to_speech.management keys` | Lists the device keys and when each was last used |
| `python -m speech_to_speech.management revoke <id>` | Removes one; its device is disconnected at once |

If `S2S_SECRETS_KEY` is lost, s2s doesn't start. Put a new one in `.env`, then forget the saved API keys and enter
them again. Models and device keys stay:

```bash
docker compose run --rm --entrypoint python s2s-remote -m speech_to_speech.management reset-api-keys
```

## The API

Everything is under `http://<server>:8766/manage/v1` and speaks JSON. Every request except `/health` needs:

```
Authorization: Bearer <MANAGEMENT_API_KEY>
Acting-Person: <ID of who is asking, for the log>
```

| Address | Methods | What for |
|---|---|---|
| `/health`, `/about`, `/status` | GET | Whether it runs, its version, and whether everything works |
| `/connections`, `/models`, `/keys` | GET, POST | List, add |
| `/connections/{id}`, `/models/{id}`, `/keys/{id}` | GET, PATCH, DELETE | Read, change, remove |
| `/keys/{id}/replace` | POST | A new key; the old one stops at once |
| `/keys/{id}/certificate` | DELETE | Let the device in with its key alone once more, see [CERTIFICATES.md](CERTIFICATES.md) |
| `/connections/{id}/test`, `/models/{id}/test` | POST | Try the real services |
| `/sessions`, `/sessions/{id}` | GET, DELETE | Who is connected; end one |
| `/usage` | GET | Totals since the start |
| `/people/{id}` | PUT, DELETE | Block or unblock with `{"blocked": true}`; delete everything they own |

### Items

The settings of connections and models are those of the [models file](MODELS.md), plus:

- `id`: never changes. Models name their connections by ID, and keys name their models by ID.
- `name`: for a model, what devices send.
- `owner`: a person's ID, or `null`. The IDs come from the management page.
- `revision`: goes up with each change. A PATCH must send the one it read, or it gets `409 changed`.
- `has_api_key` for connections, instead of the key itself.

```json
{"id": "k_5e0f…", "revision": 1, "name": "Kitchen speaker", "owner": null, "models": ["m_19c2…"], "last_used": null, "certificate": null}
```

- A PATCH changes only what it contains. `"api_key": null` removes a saved key.
- A device's key is in the answer to POST, once.
- Changing a connection's `url` requires sending its `api_key` again. Otherwise the saved one could be sent to someone
  else's server.
- Something in use can't be removed: first change the models or keys that use it.

### Errors

```json
{"error": {"code": "in_use", "message": "Used by home and skylar.", "field": null, "items": ["m_19c2…", "m_77ab…"]}}
```

The codes are `invalid` (400, `field` says what), `unauthorized` (401), `not_found` (404), `changed`, `name_taken` and `in_use` (409),
and `too_many` (429, another test is running).

### When a change takes effect

| Change | Open connections |
|---|---|
| Key removed or replaced, its owner blocked, or a model taken from it | Closed within a second |
| Certificate revoked at the CA | Closed within about half a minute |
| Model or connection changed | Closed once nobody has spoken for 30 seconds. The device gets the new settings when it reconnects |
| Anything added | Usable at once |

### Tests

A model's test asks the LLM for one word, has the voice say a sentence, and checks that speech-to-text understands it. A
connection's test tries that service alone; for a voice that no model uses yet, send `{"voice": "…"}`. Tests use the real
services, so they can cost a little credit, and leave a short chat in a Hermes profile.
