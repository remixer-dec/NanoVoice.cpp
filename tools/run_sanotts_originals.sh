#!/usr/bin/env bash
set -euo pipefail

# Generate one reference WAV for every voice package in the HF release tree.
# Paths default to the InflectNanoTTS repo, regardless of the caller's cwd.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

SANOTTS="${SANOTTS:-sanotts}"
PYTHON="${PYTHON:-python}"
SANO_REF="${SANO_REF:-$ROOT_DIR/sano-reference}"
HF_ROOT="${HF_ROOT:-$ROOT_DIR/hf/sanoTTS-GGUF}"
source "$SCRIPT_DIR/sano_voices.sh"
sano_select_voices amy amy-small hfc kristin vi id ru-irina-1p57m ru-irina-0p51m -- "$@"
(( ${#VOICES[@]} )) || exit 0

if [[ "$SANOTTS" == */* ]]; then
    [[ -x "$SANOTTS" ]] || { echo "missing executable: $SANOTTS" >&2; exit 1; }
else
    command -v "$SANOTTS" >/dev/null 2>&1 || {
        echo "missing executable in PATH: $SANOTTS" >&2
        exit 1
    }
fi

for voice in "${VOICES[@]}"; do
    reference_dir="$SANO_REF/$(reference_package_for "$voice")"
    output="$HF_ROOT/$(hf_package_for "$voice")/samples/original.wav"
    language="$(sano_language_for "$reference_dir")"
    text="$(sample_text_for "$language")"

    [[ -d "$reference_dir" ]] || {
        echo "missing voice directory: $reference_dir" >&2
        exit 1
    }
    mkdir -p "$(dirname -- "$output")"

    echo
    echo "=== $voice ==="
    echo "voice:  $reference_dir"
    echo "text:   $text"
    echo "output: $output"

    "$SANOTTS" say "$text" --voice-dir "$reference_dir" -o "$output"
done

echo
echo "Done."
