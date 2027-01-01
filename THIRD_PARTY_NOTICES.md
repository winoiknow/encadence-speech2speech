# Third-party notices

speech2speech is licensed under the [Apache License 2.0](LICENSE). It contains, downloads or builds on the work below,
which keeps its own license.

## Source code

| Work | Where | License | Copyright |
|---|---|---|---|
| [huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech) | The project this one started from (v0.2.8, May 2026). Files that came from it and were changed say so at the top. | Apache 2.0 | 2024 The HuggingFace Inc. team |
| [Silero VAD](https://github.com/snakers4/silero-vad) | `src/speech_to_speech/VAD/vad_iterator.py`, `int2float` in `utils/utils.py` | MIT ([text](src/speech_to_speech/VAD/models/LICENSE.silero-vad)) | 2020-present Silero Team |

## Models

| Model | How it gets here | License | Copyright |
|---|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | In this repository, `src/speech_to_speech/VAD/models` | MIT ([text](src/speech_to_speech/VAD/models/LICENSE.silero-vad)) | 2020-present Silero Team |
| [Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3) | Downloaded when the server image is built | BSD 2-Clause (text below) | 2024–2025 Daily |
| [ReDimNet2](https://github.com/PalabraAI/redimnet2) B6, code and weights | Downloaded when the speaker-id image is built, license file included | MIT | 2026 Palabra.ai |
| [ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Downloaded when the speaker-id image is built | Apache 2.0 | SpeechBrain |
| [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | Optional; downloaded with your own Hugging Face account at first use | CC BY 4.0 | pyannote |

## Echo cancellation in the server image

| Library | License | Copyright |
|---|---|---|
| [aec3](https://github.com/RubyBit/aec3-rs), compiled into the image through `rust/aec3_py` | MIT for the Rust code, BSD 3-Clause for the parts from WebRTC (texts below) | 2025 Angelos-Ermis Mangos; 2011 The WebRTC project authors |
| [SpeexDSP](https://github.com/xiph/speexdsp), installed from Debian | BSD 3-Clause | Xiph.Org Foundation, Jean-Marc Valin and others |

Python packages are installed from PyPI and PyTorch with their own license files. `pyproject.toml` and
`speaker-id/requirements.txt` list them.

---

## License texts

### Smart Turn

```text
BSD 2-Clause License

Copyright (c) 2024–2025, Daily

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

### aec3 and WebRTC

```text
# WebRTC Derivative Work License and Patent Grant

This repository contains a Rust port of code derived from the WebRTC project. 
The original WebRTC source code and its derived elements are subject to the license 
and patent grant below.

---

## 1. Copyright for New Contributions

The original code (the Rust implementation) written by Angelos-Ermis Mangos is 
licensed under the MIT License.

Copyright (c) 2025, Angelos-Ermis Mangos. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## 2. WebRTC Project License and Patent Grant

The following license applies to the portions of this software derived from 
the WebRTC project source code:

Copyright (c) 2011, The WebRTC project authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.
  * Neither the name of Google nor the names of its contributors may
    be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### WebRTC patent grant

```text
Additional IP Rights Grant (Patents)
"This implementation" means the copyrightable works distributed by
Google as part of the WebRTC code package.
Google hereby grants to you a perpetual, worldwide, non-exclusive,
no-charge, irrevocable (except as stated in this section) patent
license to make, have made, use, offer to sell, sell, import,
transfer, and otherwise run, modify and propagate the contents of this
implementation of the WebRTC code package, where such license applies
only to those patent claims, both currently owned by Google and
acquired in the future, licensable by Google that are necessarily
infringed by this implementation of the WebRTC code package. This
grant does not include claims that would be infringed only as a
consequence of further modification of this implementation. If you or
your agent or exclusive licensee institute or order or agree to the
institution of patent litigation against any entity (including a
cross-claim or counterclaim in a lawsuit) alleging that this
implementation of the WebRTC code package or any code incorporated
within this implementation of the WebRTC code package constitutes
direct or contributory patent infringement, or inducement of patent
infringement, then any patent rights granted to you under this License
for this implementation of the WebRTC code package shall terminate as
of the date such litigation is filed.

```
