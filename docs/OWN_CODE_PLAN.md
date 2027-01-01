# Replacing the original code: plan and progress

speech2speech started as a fork of [huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech). This
plan replaces what is left of that project's code with our own, one part at a time.

**Status, 1 January 2027: paused after step 2, at a finished point.** Steps 0 to 2 are merged, tested with a phone and a room speaker, and
released as v0.10.0. Nothing is half done. Steps 3 to 6 are still open; they are tedious and need a lot of testing.

## Progress

| Step | What | Original lines left | Status |
|---|---|---|---|
| 0 | Remove unused code, add license notices and credits | – | Done, PR #27 |
| 1 | Speech detection, and no more PyTorch in the server | – | Done, PR #28 |
| 2 | Settings, voice instructions, summaries, spoken text | – | Done, PR #29 |
| 3 | Pipeline core | 512 | Open |
| 4 | Conversation history and language model | 915 | Open |
| 5 | Realtime protocol | 1,169 | Open |
| 6 | Leftovers, tests, scripts and docs; then the notice | 92 + 3,683 tests + 343 script | Open |

The original project's share of our Python code, counted in lines that aren't empty:

| | Before step 1 | After step 1 | After step 2 (v0.10.0) |
|---|---|---|---|
| Server (`src`) | 41.4% | 37% | **30.0%** (2,688 of 8,947) |
| Tests | | | 47.6% (3,683 of 7,740) |
| Scripts | | | 19.1% (343 of 1,799) |

Count again with `python scripts/own_code_share.py --files`. It needs the full git history and counts committed lines only.
A line counts as theirs if git traces it to the fork point or earlier, also when it has moved to another file.

**Fork point:** `99907c8ce393409ddf1fbc0287c89c2a8a2364ec` (v0.2.8, 26 May 2026).

## Is it worth finishing?

- **Needed for:** removing the original project's notice, or publishing under a different license.
- **Not needed for:** using, changing, sharing or selling it. Apache 2.0 allows all of that as long as the notices stay.
- Steps 1 and 2 also brought a smaller image, less memory use and fixed bugs. Steps 3 to 5 replace code that works
  well, so expect mostly ownership from them, with a risk of new bugs in interruptions and turn order.
- Before removing the notice or changing the license, ask a lawyer. This is a rewrite by people and an AI assistant that
  have seen the original, not a clean-room one, and that question and the one about AI-written code are legal ones.

## How each step is done

1. **Describe** what the part does in a document in `docs/`, without code. Examples: `SPEECH_DETECTION.md` and
   `SETTINGS_AND_PROMPTS.md`.
2. **Record** what the old version does in fixed situations, including odd ones and thousands of random ones.
3. **Build** the new version from the description, with our own structure, names and wording. Take nothing from the
   original project, newer versions included.
4. **Compare** both versions on the same situations. Explain every difference; keep it only if it fixes something.
5. **Check:** all tests, `ruff`, `mypy`, the package and `tests/install_smoke.py`, then eight simultaneous conversations
   with `scripts/stress_sessions.py`.
6. **Use it for real** before the next step: at least one phone and one room speaker, with interruptions, tools, a long
   pause for thought and a goodbye. Then read the log. Keep the previous image to go back to.

One step per branch and pull request. Settings, events and behavior stay the same for clients. v0.10.0 is the version to
compare step 3 with.

What the finished steps showed:

- Step 1: recorded audio and 4,000 random runs, with the clock under control, made the comparison exact.
- Step 2: 331 of 338 recorded start commands and variables gave the same result; the other 7 were harmless. The comparison
  also uncovered old bugs: lost Hindi vowel signs and Chinese, Japanese and Arabic punctuation, and a log message that
  could contain parts of a conversation.

## What is left

### Step 3: pipeline core

| File | Original lines |
|---|---|
| `baseHandler.py` | 91 |
| `pipeline/messages.py` | 79 |
| `STT/transcription_notifier.py` | 58 |
| `pipeline/__init__.py` | 54 |
| `pipeline/cancel_scope.py` | 42 |
| `pipeline/events.py` | 39 |
| `pipeline/handler_types.py`, `queue_types.py`, `control.py` | 72 |
| `pipeline/session_pipeline.py`, `services.py` | 35 |
| `utils/thread_manager.py` | 28 |
| `s2s_pipeline.py` | 14 |

The smallest step, but every other part builds on it. Describe first: how a handler starts, ends a conversation and stops;
the order of messages; and what an interruption makes outdated. Record with fake handlers, because there are no models here.

### Step 4: conversation history and language model

| File | Original lines |
|---|---|
| `LLM/chat.py` | 565 |
| `LLM/responses_api_language_model.py` | 333 |
| `LLM/reply_router.py`, `history_summary.py` | 17 |

- Remove `Chat.to_transformers_chat` and the `Transformers…` classes first. Only tests use them.
- Hard parts: tool results that arrive late or out of order, summaries made in the background while the conversation goes
  on, and what the history keeps of an interrupted reply.
- Record requests and streamed answers for both kinds of backend, Responses API and Hermes.

### Step 5: realtime protocol

| File (in `api/openai_realtime/`) | Original lines |
|---|---|
| `service.py` | 276 |
| `handlers/response.py` | 255 |
| `websocket_router.py` | 212 |
| `handlers/audio.py` | 119 |
| `handlers/conversation.py` | 113 |
| `runtime_config.py` | 67 |
| `handlers/session.py`, `base.py`, `__init__.py` | 83 |
| `server.py` | 44 |

The riskiest step: the phone app, the room speaker and other clients depend on the exact events and their order. Record
complete conversations as lists of events and compare those. The event names and fields come from OpenAI's public
Realtime API and stay as they are.

### Step 6: leftovers, tests, docs, notice

- 92 lines spread over 14 files of `src`, mostly single lines. `VAD/speech_detector.py` (24) and the three text-to-speech
  handlers (41) have the most.
- Tests: `test_realtime_service.py` (1,202), `test_chat.py` (1,003), `test_openai_client.py` (507),
  `test_websocket_router.py` (415) and `test_responses_api_language_model.py` (187) hold 90% of the original lines.
  Write new ones from the descriptions, ideally together with steps 3 to 5.
- `scripts/listen_and_play_realtime.py` (343) is completely theirs: replace or remove it.
- Not Python, so not counted: `docs/README.upstream.md`, `logo.png`, and the files that say they came from the original
  project (`.dockerignore`, `.gitignore`, `.github/workflows/ci.yml`, `pyproject.toml`). Check the Dockerfile as well.
- Last: the file headers, `LICENSE`, `README.md`, `CHANGELOG.md` and `THIRD_PARTY_NOTICES.md`. The notices for Silero VAD,
  Smart Turn, the speaker models and the echo cancellation stay, because we still use those.
- The old code stays in the git history, under its own license.

## Loose ends, independent of the steps

- `speaker_id/correction_tracker.py` is our own but unused: keep or remove?
- `transformers` is installed only for Smart Turn's audio features. Our own version of those would make the image smaller.
- A short noise such as a cough can still interrupt a reply.

## Starting again

1. Read this page and the two descriptions named above.
2. Run `python scripts/own_code_share.py --files` and compare with the numbers here.
3. Start a branch for step 3 and write its description first.
4. Update the tables here at the end of every step.
