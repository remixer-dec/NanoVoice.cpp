# NanoVoice

Offline text-to-speech for microcontrollers and low-memory inference. NanoVoice
is a C++/GGML runtime for several compact TTS models, optimized for an ESP32-S3
with 8 MB of PSRAM and can be built for any platform for CPU inference. Inference
needs no Python and no network.

| Model | Languages and voices | Time to speech | RTF | Peak RAM | Download size | License |
| --- | --- | --- | --- | --- | --- | --- |
| [Inflect Atom v3](https://huggingface.co/remixerdec/Inflect-Atom-v3-GGUF) | English: x6 | 1.4 s cold, 0.8 s warm | 0.72 | 2.5 MB | 0.64 MB + 8.25 MB lexicon | Apache-2.0 |
| [Chotu-TTS v0.3](https://huggingface.co/remixerdec/Chotu-TTS-v0.3-GGUF) | English: x8 | 1.2 s warm, 1.7 s cold | 0.92–1.10<br>depending on voice | 2.4 MB | 0.75 MB + 8.25 MB lexicon | Apache-2.0 |
| [sanoTTS Piperlite](https://huggingface.co/remixerdec/SanoTTS-GGUF) | English: x4; Vietnamese: x1; Indonesian: x1; Russian: x2 | 3.0 s | N/A | 2.4 MB | 0.34–1.12 MB per voice + lexicon | GPL-3.0 |
| [Inflect-Nano v1](https://huggingface.co/remixerdec/Inflect-Nano-v1-GGUF) | English | 3.5 s Griffin-Lim<br>15.3 s neural | N/A | 1.3 MB Griffin-Lim<br>4.7 MB neural | 2.9 MB + 2.5 MB dictionary | Apache-2.0 |
| [Inflect-Nano v2](https://huggingface.co/remixerdec/Inflect-Nano-v2-GGUF) | English | 20.1 s | N/A | 6.4 MB | 2.50 MB + 1.6 MB lexicon | Apache-2.0 |
| [Inflect-Micro v2](https://huggingface.co/remixerdec/Inflect-Micro-v2-GGUF) | English | N/A | N/A | — | 5.46 MB + 1.6 MB lexicon | Apache-2.0 |

Model links go to the converted GGUF weights. The upstream models are
[Inflect-Nano v1](https://huggingface.co/owensong/Inflect-Nano-v1),
[Inflect-Nano v2](https://huggingface.co/owensong/Inflect-Nano-v2/),
[Inflect-Micro v2](https://huggingface.co/owensong/Inflect-Micro-v2/),
[Inflect Atom v3](https://huggingface.co/owensong/Inflect-Atom-v3),
[Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) and the
[sanoTTS](https://github.com/Ampixa/sanoTTS) Piperlite architecture.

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
tools/convert_sano.py            Sano: canonical Piperlite GGUF conversion
tools/compile-sano-lexicon.py    Sano: Piper phoneme lexicon
tools/convert_atom.py            Inflect Atom: export to lossless F32 GGUF
tools/quantize_atom.py           Inflect Atom: Q4_0 and Q2_K from the F32 GGUF
tools/compile-atom-lexicon.py    Inflect Atom, Chotu: Misaki dictionaries to lexicon.alx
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

For edge devices, compile with `INFLECT_LOW_MEMORY`. This enables flash/file-backed CMU lookup, defers vocoder loading until after acoustic inference, releases acoustic memory before vocoding, and uses smaller vocoder chunks. Low-memory build currently stays under 9MB of RAM during inference on Linux; ESP32-S3 figures are in the table above. Use `INFLECT_MEM_TRACE=1` env. variable to trace memory usage.

```bash
cmake -S . -B build-lowmem -DINFLECT_LOW_MEMORY=ON
cmake --build build-lowmem -j

# or
INFLECT_LOW_MEMORY=1 BUILD_DIR=build/lowmem ./tools/build.sh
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

## Inflect Nano v2

V2 uses one unified `inflect-v2` GGUF plus a flash-backed `IVL2` lexicon.

Nano-v2 and Micro-v2 use the same GGUF architecture identifier. Active channel
dimensions are read from GGUF metadata; the converter reads them from each
release's `config.json`. Runtime inference never reads a PyTorch checkpoint or
configuration JSON.

```bash
./build/<os>-<arch>/nanovoice \
  --model-family v2 \
  --v2-model /path/to/inflect_nano_v2_f32.gguf \
  --v2-lexicon /path/to/lexicon.bin \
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

## Sano Piperlite

NanoVoice supports the Piperlite graph from
[sanoTTS](https://github.com/Ampixa/sanoTTS). This support is for Piperlite;
the separate Sano Heart/Nano architecture is not part of this runtime.

Conversion and lexicon generation run on the host. The converter needs Python,
NumPy, and the `gguf` package. Lexicon generation also needs the host eSpeak
and phonemizer dependencies used by sanoTTS.

Convert the canonical Sano Piperlite GGUF and compile its runtime lexicon:

```bash
python tools/convert_sano.py \
  --input /path/to/canonical-sano-piperlite.gguf \
  --config /path/to/manifest.json \
  --phoneme-config /path/to/piper-phoneme-config.json \
  --output /path/to/sano_piperlite.gguf \
  --quantize q4_0_e

python tools/compile-sano-lexicon.py \
  --phoneme-config /path/to/piper-phoneme-config.json \
  --cmudict /path/to/cmudict.bin \
  --format snl2 \
  --output /path/to/sano_lexicon.snl
```

Use the existing build and run instructions above with these Sano-specific
options:

- `--model-family sano`: select the Sano Piperlite runtime
- `--sano-model /path/to/sano_piperlite.gguf`: load the converted model
- `--sano-lexicon /path/to/sano_lexicon.snl`: load the compiled lexicon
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
  --atom-model /path/to/atom-v3.gguf \
  --atom-lexicon /path/to/atom-lexicon.alx \
  --voice james \
  -t "Hello world." \
  -o output.wav
```

## Chotu-TTS v0.3

Chotu-TTS is an 806K-parameter streaming model with eight English voices. A
weight-tied transformer predicts durations and acoustic features, and a small
ConvNeXt network drives a pulse-and-noise vocoder, so no neural waveform decoder
is needed. Output is 24 kHz. The GGUF is converted from the fp32 export and can
be quantized to as little as 0.43 MB. Chotu shares Atom's phoneme vocabulary and
lexicon. On the ESP32-S3 it runs at about realtime (RTF 0.92–1.10, the upper
end on some long sentences), and playback starts before synthesis finishes.

```bash
./build/<os>-<arch>/nanovoice \
  --chotu-model /path/to/chotu-v0.3.gguf \
  --chotu-lexicon /path/to/atom-lexicon.alx \
  --voice af_heart \
  -t "Hello world." \
  -o output.wav
```
