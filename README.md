# NanoVoice

Offline text-to-speech for microcontrollers and low-memory inference. NanoVoice
is a C++/GGML runtime for several compact TTS models, optimized for an ESP32-S3
with 8 MB of PSRAM and can be built for any platform for CPU inference. Inference
needs no Python and no network.

| Model | Languages and voices | Time to speech | RTF | Peak RAM | Download size | License |
| --- | --- | --- | --- | --- | --- | --- |
| [Inflect Atom v3](https://huggingface.co/remixerdec/Inflect-Atom-v3-GGUF) | English: x6 | 1.0 s cold, 0.5 s warm | 0.66–0.74 | 1.1–2.1 MB | 0.64 MB + 1.99 MB lexicon | Apache-2.0 |
| [Chotu-TTS v0.3](https://huggingface.co/remixerdec/Chotu-TTS-v0.3-GGUF) | English: x8 | 1.9 s cold, 1.2 s warm | 0.91–1.10<br>depending on voice | 2.5–3.0 MB | 0.75 MB + 1.99 MB lexicon | Apache-2.0 |
| [sanoTTS tiny](https://huggingface.co/remixerdec/SanoTTS-GGUF) (26K) | English: x1 | 0.5 s | 0.32–0.33 | 0.4–0.7 MB | 0.04 MB + 0.52 MB lexicon | GPL-3.0 |
| [sanoTTS nano](https://huggingface.co/remixerdec/SanoTTS-GGUF) (110K) | Russian: x1; Spanish: x1 | 0.6 s | 0.45–0.63 | 0.6–0.9 MB | 0.11 MB + 0.26–0.41 MB lexicon | GPL-3.0 |
| [sanoTTS Piperlite](https://huggingface.co/remixerdec/SanoTTS-GGUF) | English: x4; Vietnamese: x1; Indonesian: x1; Russian: x2 | 1.6 s (0.51M voice) | 1.5–1.9 (0.51M voice) | 1.3–2.0 MB (0.51M voice) | 0.34–1.12 MB per voice + lexicon | GPL-3.0 |
| [Inflect-Nano v1](https://huggingface.co/remixerdec/Inflect-Nano-v1-GGUF) | English | 3.5 s Griffin-Lim<br>15.3 s neural | N/A | 1.3 MB Griffin-Lim<br>4.7 MB neural | 2.9 MB + 2.5 MB dictionary | Apache-2.0 |
| [Inflect-Nano v2](https://huggingface.co/remixerdec/Inflect-Nano-v2-GGUF) | English | 20.1 s | N/A | 6.4 MB | 2.50 MB + 1.6 MB lexicon | Apache-2.0 |
| [Inflect-Micro v2](https://huggingface.co/remixerdec/Inflect-Micro-v2-GGUF) | English | N/A | N/A | — | 5.46 MB + 1.6 MB lexicon | Apache-2.0 |

Measured on an ESP32-S3. Time to speech is for the word "hey", from request to
first audio, including model loading when cold. RTF is synthesis time without
loading divided by audio length; below 1 is faster than realtime. RAM ranges run
from "hey" to a 75-character sentence. Larger Piperlite voices are slower and
need more memory.

Model links go to the converted GGUF weights. The upstream models are
[Inflect-Nano v1](https://huggingface.co/owensong/Inflect-Nano-v1),
[Inflect-Nano v2](https://huggingface.co/owensong/Inflect-Nano-v2/),
[Inflect-Micro v2](https://huggingface.co/owensong/Inflect-Micro-v2/),
[Inflect Atom v3](https://huggingface.co/owensong/Inflect-Atom-v3),
[Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) and the
[sanoTTS](https://github.com/Ampixa/sanoTTS) Piperlite, nano and tiny voices.

This repo contains the runtime, conversion helpers, and parity/debug tooling.
CPU inference is supported, including the low-memory ESP32-S3 path.

## Layout

```text
src/                             runtime and CLI
ggml/                            vendored GGML submodule
tools/                           build, parity and debug helpers
tools/convert.py                 Inflect v1: PyTorch checkpoint to GGUF
tools/compile_cmudict.py         Inflect v1: cmudict.rep to cmudict.bin
tools/convert_v2.py              Inflect v2: checkpoint to GGUF, quantization
tools/compile-v2-lexicon.py      Inflect v2: eSpeak lexicon to lexicon.bin
tools/convert_sano.py            Sano: voice package (Piperlite, nano, tiny) to GGUF
tools/quantize_sano.py           Sano: calibrated Q2_K, and nano/tiny Q8_0/Q4_0, from the F32 GGUF
tools/compile-sano-lexicon.py    Sano: word list to Piper phoneme dictionary (SNL2)
tools/convert_atom.py            Inflect Atom: export to lossless F32 GGUF
tools/quantize_atom.py           Inflect Atom: Q4_0 and Q2_K from the F32 GGUF
tools/compile-atom-lexicon.py    Inflect Atom, Chotu: Misaki dictionaries to one dictionary (ALX2)
tools/compile-ruleset.py         Sano, Atom, Chotu: dictionary to the runtime lexicon.nvl
tools/convert_chotu.py           Chotu: ONNX export to lossless F32 GGUF
tools/quantize_chotu.py          Chotu: Q8_0, Q4_0 and Q2_K from the F32 GGUF
```

## Build

With CMake:

```bash
cmake -S . -B build
cmake --build build -j
```

Both CMake and `tools/build.sh` place the CLI binary under `build/<os>-<arch>/nanovoice`.

With the fallback script:

```bash
./tools/build.sh
```

### Low-memory build

For edge devices, compile with `LOW_MEMORY_DEVICE`. This enables flash/file-backed CMU lookup, defers vocoder loading until after acoustic inference, releases acoustic memory before vocoding, and uses smaller vocoder chunks. Low-memory build currently stays under 9MB of RAM during inference on Linux; ESP32-S3 figures are in the table above. Use `MEM_TRACE=1` env. variable to trace memory usage.

```bash
cmake -S . -B build-lowmem -DLOW_MEMORY_DEVICE=ON
cmake --build build-lowmem -j

# or
LOW_MEMORY_DEVICE=1 BUILD_DIR=build/lowmem ./tools/build.sh
```

## GGML patches

Local GGML changes live in `patches/ggml/` so the nested `ggml` submodule can be reset and patched reproducibly.

From this directory, apply them with:

```bash
(cd ggml && git apply ../patches/ggml/*.patch)
```

To refresh the patch after editing `ggml`:

```bash
git -C ggml diff --binary > patches/ggml/0001-esp32-low-memory-support.patch
```

## Run

The CLI expects explicit asset paths:

```bash
./build/<os>-<arch>/nanovoice \
  -a /path/to/inflect_acoustic.gguf \
  -v /path/to/inflect_vocoder.gguf \
  -d /path/to/cmudict.bin \
  -t "Hello, this is a test." \
  -o output.wav
```

`--model DIR [--voice NAME]` instead finds the model in a directory, the same
way the device walks `/sdcard/tts`: every `.gguf` in it or up to three folders
below is recognized by its architecture and paired with the nearest lexicon
of its kind (`.nvl`, or `.bin` for v1 and v2) and, for v1, the nearest
vocoder. A model is named after its folder when it is the only one there,
otherwise after its file. `--voice` picks a model by that name, or names an
Atom or Chotu speaker; without it the first model found is used.

## Inflect Nano v2

V2 uses one unified `inflect-v2` GGUF plus a flash-backed `IVL2` lexicon.

Nano-v2 and Micro-v2 use the same GGUF architecture identifier. Active channel
dimensions are read from GGUF metadata; the converter reads them from each
release's `config.json`. Runtime inference never reads a PyTorch checkpoint or
configuration JSON.

```bash
./build/<os>-<arch>/nanovoice \
  --model-family v2 \
  --model /path/to/inflect_nano_v2_f32.gguf \
  --lexicon /path/to/lexicon.bin \
  --speed 1.0 \
  --variation 0.667 \
  --seed 7 \
  --decoder-chunk-frames 32 \
  -t "A small voice can still have something meaningful to say." \
  -o output.wav
```

`--variation` controls latent sampling noise: `0` disables it and `1` uses the
full learned variance. `--seed` makes synthesis deterministic.

`--token-file tokens.txt` bypasses text processing with a whitespace- or
comma-separated list of unblanked token IDs. The runtime inserts blank token
`0` between them, which is useful for testing exact pronunciations or frontend
output.

## Sano

NanoVoice runs three [sanoTTS](https://github.com/Ampixa/sanoTTS) graphs under
one `sanotts` model family; the GGUF's `sanotts.graph` key picks the runtime:

- `piperlite`: duration and acoustic front with a neural decoder.
- `nano`: the same front predicting mel frames, then a small network that
  drives a harmonic-plus-noise synthesizer (e.g. `ru-irina-nano`).
- `tiny`: one small network from phonemes to synthesizer controls
  (e.g. `en-hfc-26k`).

Conversion and lexicon generation run on the host. The converters need Python,
NumPy, and the `gguf` package. Lexicon generation also needs the host eSpeak
and phonemizer dependencies used by sanoTTS. All graphs share the lexicon
format.

Convert any Sano voice package (Piperlite, nano or tiny) to a lossless F32
GGUF, then quantize it, and compile its runtime lexicon:

```bash
python tools/convert_sano.py --package /path/to/ru-irina-nano \
  --output /path/to/sano-ru-irina-nano-f32.gguf --quantize f32
python tools/quantize_sano.py --type q8_0 \
  --in /path/to/sano-ru-irina-nano-f32.gguf \
  --out /path/to/sano-ru-irina-nano-q8_0.gguf
```

Piperlite packages also convert straight to `--quantize q4_0_e` or `q8_0`.
Q2_K (any graph) and the nano/tiny Q4_0 are calibrated on text in the voice's
language:

```bash
build/quant-calibrate sano /path/to/sano-amy-f32.gguf /path/to/lexicon.nvl \
  tools/quant-calibration.txt amy.stats
python tools/quantize_sano.py --type q2_k --stats amy.stats --refine \
  --in /path/to/sano-amy-f32.gguf --out /path/to/sano-amy-q2_k.gguf
```

```bash
python tools/compile-sano-lexicon.py \
  --phoneme-config /path/to/piper-phoneme-config.json \
  --cmudict /path/to/cmudict.bin \
  --format snl2 \
  --output /path/to/sano-dictionary.nvl
python tools/compile-ruleset.py --lexicon /path/to/sano-dictionary.nvl --output /path/to/lexicon.nvl
```

Use the existing build and run instructions above with these Sano-specific
options:

- `--model /path/to/sano-amy.gguf`: load the converted model
- `--lexicon /path/to/lexicon.nvl`: load the compiled lexicon
- `--speaking-rate 1.0`: set the Sano speaking rate

### Griffin-Lim backend

The neural vocoder is the default quality path. For lower memory and faster experiments, add:

```bash
+  --vocoder-backend griffin_lim
```

This synthesizes waveform audio from the acoustic mel output with Griffin-Lim and gives a robotic vibe to it. The vocoder model is not loaded, so `-v` is not used. You can also set `INFLECT_VOCODER_BACKEND=griffin_lim`.

Griffin-Lim applies only to v1. V1 exposes an 80-bin mel magnitude estimate
before vocoding; v2 is a VITS model whose expanded latent is consumed directly
by its learned waveform decoder. The v2 latent is not a mel or STFT magnitude,
so passing it to Griffin-Lim would not be a valid alternate decoder.

## Inflect Atom v3

Atom has no neural vocoder: a 157K-parameter network predicts pitch and
spectral envelopes, and DSP renders the audio. It streams audio while it
synthesizes and reaches faster than realtime on the ESP32-S3, where it is the
fastest and the recommended model.

```bash
./build/<os>-<arch>/nanovoice \
  --model /path/to/atom-v3.gguf \
  --lexicon /path/to/lexicon.nvl \
  --voice james \
  -t "Hello world." \
  -o output.wav
```

## Chotu-TTS v0.3

Chotu-TTS is an 806K-parameter streaming model with eight English voices. A
weight-tied transformer predicts durations and acoustic features, and a small
ConvNeXt network drives a pulse-and-noise vocoder, so no neural waveform decoder
is needed. Output is 24 kHz. The GGUF is converted from the fp32 export and can
be quantized to as little as 0.42 MB. Chotu shares Atom's phoneme vocabulary and
lexicon. On the ESP32-S3 it runs at about realtime (RTF 0.91–1.10), and playback starts
before synthesis finishes.

```bash
./build/<os>-<arch>/nanovoice \
  --model /path/to/chotu-v0.3.gguf \
  --lexicon /path/to/lexicon.nvl \
  --voice af_heart \
  -t "Hello world." \
  -o output.wav
```
