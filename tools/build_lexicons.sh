#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

PYTHON="${PYTHON:-python}"
SANO_REF="${SANO_REF:-$ROOT_DIR/sano-reference}"
COMPILER="${COMPILER:-$SCRIPT_DIR/compile-sano-lexicon.py}"
DATA_DIR="${DATA_DIR:-$SANO_REF/lexicons}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/out}"
JOBS="${JOBS:-1}"

source "$SCRIPT_DIR/sano_voices.sh"
sano_select_voices vi id ru-irina-1p57m ru-irina-0p51m -- "$@"
(( ${#VOICES[@]} )) || exit 0

mkdir -p "$OUT_DIR"

for voice in "${VOICES[@]}"; do
    reference_dir="$SANO_REF/$(reference_package_for "$voice")"
    language="$(sano_language_for "$reference_dir")"
    words="${WORD_LIST:-$DATA_DIR/${language}_words.txt}"
    [[ -f "$words" ]] || { echo "missing word list: $words" >&2; exit 1; }
    "$PYTHON" "$COMPILER" \
        --phoneme-config "$reference_dir/piper-phoneme-config.json" \
        --word-list "$words" \
        --text "$(sample_text_for "$language")" \
        --format "${LEXICON_FORMAT:-snl2}" \
        --jobs "$JOBS" \
        --output "$OUT_DIR/sano_lexicon_${voice}.snl"
done
