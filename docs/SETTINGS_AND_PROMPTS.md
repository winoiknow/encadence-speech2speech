# Settings, prompts and spoken text

How the server reads its settings, what it tells the language model about speaking, and what it does with the text that
comes back. The files named here follow this description; change both together.

## Settings (`settings.py`)

- A setting has a name, a type and a default. Most also have a start option, an environment variable, or both.
- Order: **start option**, then **environment variable**, then **default**.
- An option can be written with `_` or `-` (`--log_level`, `--log-level`), and with a space or `=` before its value.
- On/off options work as `--compact_history`, `--compact_history false` and `--no_compact_history`. Accepted words:
  `true`, `yes`, `t`, `y`, `1` and `false`, `no`, `f`, `n`, `0`.
- Instead of options, the only argument can be a `.json` file with option names as keys. Names it doesn't know are
  ignored, so that one file can serve several versions.
- An empty environment variable counts as an empty text. Only `TTS_OPENAI_PATH` and `TTS_OPENAI_SOURCE_SAMPLE_RATE` go
  back to their default when empty.
- Options that older versions needed are accepted and do nothing (`RETIRED_OPTIONS`).
- A wrong value, an unknown option or a variable that isn't a number stops the start, with a message that names it.
  The message never repeats the value, which could be a key put in the wrong place.

Each part of the server gets its own section (`Settings.llm`, `Settings.stt`, …). A section's field names are the names
of the arguments its handler's `setup()` takes. Every conversation works on a copy, made with `Settings.copy()`.

## Voice instructions (`LLM/voice_prompt.py`)

The client's own instructions are placed between two texts of ours:

1. **Before:** this is a spoken conversation, and the instructions that follow decide on role, tone and length.
2. **After:** how to speak. It comes last because models follow the last thing they read most closely. Short answers
   unless more is wanted, only words that can be spoken, and tools only when the request needs one.

A client without instructions gets none of this.

## Summaries of long conversations (`LLM/history_summary.py`)

- When a conversation grows past `chat_size`, the older part is given to the model to summarize, in the background.
- The model sees what was said and which tools were used with what result, but no instructions and no pictures.
- It answers with a JSON object holding two texts: what the user wanted, and what the assistant did. Text or code fences
  around the object are ignored.
- If either text is missing, the summary fails and the conversation stays as it was. The error doesn't quote the answer,
  because errors are logged and conversations must not be.
- With Hermes none of this happens, since Hermes keeps the history.

## Spoken text (`LLM/spoken_text.py`)

- Letters, digits and accents of every language, spaces, line breaks, punctuation and currency signs stay.
- Curly quotes become straight ones. Everything else, such as emoji, is removed.
- A language code may end in `-auto` when it was detected and not chosen; the ending is removed.

## Delivering a reply (`LLM/reply_router.py`)

- Every piece of a reply goes to the client, with its tool calls. Its text, if any, also goes to text-to-speech.
- Token counts go only to the client. The end of a reply goes only to text-to-speech.
- Text is logged at debug level only, and of tool calls only the names.
