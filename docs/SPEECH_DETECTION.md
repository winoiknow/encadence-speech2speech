# Speech detection

How the server decides that someone started or stopped talking. The code in `src/speech_to_speech/VAD` follows this
description; change both together.

## The steps

The microphone arrives in pieces of 32 ms (512 samples at 16 kHz). Each piece passes through:

1. **Noise gate** (`noise_gate.py`): is it loud enough to be a person, and not the assistant's own voice?
2. **Silero** (`silero_onnx.py`): how likely is it speech, from 0 to 1? A piece the gate stopped is scored as silence.
3. **Segmenter** (`segmenter.py`): where does a stretch of speech begin and end?
4. **Smart Turn** (`smart_turn.py`, optional): was that pause the end of the turn, or is the person still thinking?

`speech_detector.py` connects the steps and tells the rest of the server what happened.

With echo cancellation there are two versions of each piece. The cleaned one is used to **decide**, the original one is
**kept** for voice recognition, because cleaning also damages the user's voice while both are talking.

## Noise gate

- **Assistant silent:** the original piece must reach `input_rms_gate`.
- **Assistant speaking:** the cleaned piece must reach `input_rms_gate_far`, and so must at least `far_sustain_min` of the
  last `far_sustain_window` pieces, this one included. What is left of an echo comes in short spikes; speech lasts.
- The history starts over when the assistant falls silent.
- A level of 0 switches that gate off.

## Segmenter

- Speech **begins** with a piece that scores at least `thresh`. The last `speech_pad_ms` of audio before it is added in
  front, so the first sound isn't cut off.
- A **pause begins** with a piece that scores more than 0.15 below `thresh`. Scores in between neither begin nor end a
  pause. A piece that reaches `thresh` ends the pause.
- Speech **ends** with a piece that scores more than 0.15 below `thresh` once `min_silence_ms` have passed since the
  first quiet piece. The pause is kept in the audio.

## Turns

- The client hears **speech started** once `min_speech_ms` have been collected since speech began, or together with the
  end if the speech was shorter. The start time lies where speech began.
- A stretch shorter than `min_speech_ms` or longer than `max_speech_ms`, counting the audio added in front and the pause,
  is thrown away. If the client was told that it started, it is told that it stopped.
- Without Smart Turn every other stretch is a turn. At the end of a turn the detector stops listening until the server
  lets it listen again, tells the client **speech stopped**, and passes the audio on.
- The client can change `threshold` and `silence_duration_ms` at any time through `turn_detection`.

With Smart Turn:

- A pause of `turn_min_silence_ms` is enough to ask it, and the client's `silence_duration_ms` is ignored.
- If it says **complete**, everything said in this turn is passed on as one piece.
- If it says **incomplete**, the speech so far is held and listening continues. The turn still ends after
  `turn_hold_grace_ms` without new speech, or at the first pause after `turn_max_s` of speech.
- If Smart Turn can't be loaded, the detector works without it. If it fails later, that turn counts as complete.

## Between conversations

Everything is forgotten when a session ends, except the settings.
