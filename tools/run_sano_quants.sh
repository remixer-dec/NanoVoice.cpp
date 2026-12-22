#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./tools/run_sano_quants.sh vi id
#   ./tools/run_sano_quants.sh --language ru
#
# Language word lists are read from sano-reference/lexicons/.
# WORD_LIST can override the source for a selected voice.
#
# Paths default to the InflectNanoTTS repo, regardless of the caller's cwd.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

SANO_REF="${SANO_REF:-$ROOT_DIR/sano-reference}"
HF_ROOT="${HF_ROOT:-$ROOT_DIR/hf/sanoTTS-GGUF}"
target_os="$(uname -s | tr '[:upper:]' '[:lower:]')"
target_arch="$(uname -m)"
[[ "$target_os" != darwin ]] || target_os=macos
[[ "$target_arch" != aarch64 ]] || target_arch=arm64
BIN="${BIN:-$ROOT_DIR/build/$target_os-$target_arch/nanovoice}"
PYTHON="${PYTHON:-python}"
CONVERTER="${CONVERTER:-$SCRIPT_DIR/convert_sano.py}"
QUANTIZER="${QUANTIZER:-$SCRIPT_DIR/quantize_sano.py}"
CALIBRATE="${CALIBRATE:-$ROOT_DIR/build/quant-calibrate}"
LEXICON_COMPILER="${LEXICON_COMPILER:-$SCRIPT_DIR/compile-sano-lexicon.py}"
LEXICON_SOURCE_DIR="${LEXICON_SOURCE_DIR:-$SANO_REF/lexicons}"
RULESET_COMPILER="${RULESET_COMPILER:-$SCRIPT_DIR/compile-ruleset.py}"
LEXICON_OUT_DIR="${LEXICON_OUT_DIR:-$ROOT_DIR/out/lexicons}"
JOBS="${JOBS:-4}"

source "$SCRIPT_DIR/sano_voices.sh"
sano_select_voices vi id ru-irina-1p57m ru-irina-0p51m -- "$@"
(( ${#VOICES[@]} )) || exit 0

# ---- helpers ------------------------------------------------------------

require_file() {
    [[ -f "$1" ]] || { echo "missing file: $1" >&2; exit 1; }
}

require_exec() {
    [[ -x "$1" ]] || { echo "missing executable: $1" >&2; exit 1; }
}

build_lexicon() {
    local language="$1"
    local phoneme_config="$2"
    local out_dir="$3"
    local sample_text="$4"

    # The SNL2 source stays in out/lexicons/ for recompiling; the package
    # gets the SNLR ruleset compiled from it.
    local source="$LEXICON_OUT_DIR/sano-$language-snl2.nvl"
    local lexicon="$out_dir/lexicon.nvl"
    local full_words="${WORD_LIST:-$LEXICON_SOURCE_DIR/${language}_words.txt}"
    local manifest=()
    [[ ! -f "$out_dir/manifest.json" ]] || manifest=(--manifest "$out_dir/manifest.json")

    require_file "$full_words"
    echo "  lexicon: using word list $full_words" >&2
    mkdir -p "$LEXICON_OUT_DIR"
    "$PYTHON" "$LEXICON_COMPILER" \
        --phoneme-config "$phoneme_config" \
        --word-list "$full_words" \
        --text "$sample_text" \
        --format "${LEXICON_FORMAT:-snl2}" \
        --output "$source" \
        --jobs "$JOBS" >&2
    "$PYTHON" "$RULESET_COMPILER" --lexicon "$source" --output "$lexicon" ${manifest[@]+"${manifest[@]}"} >&2

    echo "$lexicon"
}

convert_quant() {
    local quant_name="$1"       # filename-facing name
    local quant_mode="$2"       # convert_sano --quantize value
    local input="$3"
    local manifest="$4"
    local phoneme_config="$5"
    local output="$6"

    local extra=()

    case "$quant_name" in
        q8_0)
            ;;
        q4_0)
            # File/UX name is q4_0, converter mode is q4_0_e.
            extra+=(--quantize-front)
            ;;
        *)
            echo "unknown quant: $quant_name" >&2
            exit 2
            ;;
    esac

    local args=(
        --input "$input"
        --config "$manifest"
        --phoneme-config "$phoneme_config"
        --output "$output"
        --quantize "$quant_mode"
    )
    if (( ${#extra[@]} > 0 )); then
        args+=("${extra[@]}")
    fi

    echo "  convert: $quant_name -> $output"
    "$PYTHON" "$CONVERTER" "${args[@]}"
}

# Q2_K: calibrated from a lossless F32 conversion, see tools/quantize_sano.py.
quantize_q2k() {
    local input="$1" manifest="$2" phoneme_config="$3" lexicon="$4" language="$5" output="$6"
    local work calibration="$SCRIPT_DIR/quant-calibration-$language.txt"
    [[ -f "$calibration" ]] || calibration="$SCRIPT_DIR/quant-calibration.txt"
    work="$(mktemp -d)"
    echo "  convert: q2_k -> $output (calibration $calibration)"
    "$PYTHON" "$CONVERTER" --input "$input" --config "$manifest" \
        --phoneme-config "$phoneme_config" --output "$work/f32.gguf" --quantize f32
    "$CALIBRATE" sano "$work/f32.gguf" "$lexicon" "$calibration" "$work/stats" 2>/dev/null
    "$PYTHON" "$QUANTIZER" --type q2_k --in "$work/f32.gguf" --out "$output" \
        --stats "$work/stats" --refine
    rm -rf "$work"
}

synthesize_sample() {
    local model="$1"
    local lexicon="$2"
    local text="$3"
    local wav="$4"

    echo "  sample:  $wav"
    "$BIN" \
        --model-family sano \
        --sano-model "$model" \
        --sano-lexicon "$lexicon" \
        --speaking-rate 1.0 \
        -t "$text" \
        -o "$wav"
}

# ---- main ---------------------------------------------------------------

require_file "$CONVERTER"
require_file "$LEXICON_COMPILER"
require_exec "$BIN"
require_exec "$CALIBRATE"

for voice in "${VOICES[@]}"; do
    raw_name="$(reference_package_for "$voice")"

    raw_dir="$SANO_REF/$raw_name"
    language="$(sano_language_for "$raw_dir")"
    input="$raw_dir/${INPUT_FILENAME:-${raw_name}-f32.gguf}"
    if [[ ! -f "$input" && -z "${INPUT_FILENAME:-}" ]]; then
        # Packages may call the canonical GGUF model.gguf or mode.gguf.
        # Select an arbitrary filename only when there is exactly one GGUF.
        candidates=()
        for candidate in "$raw_dir"/*.gguf; do
            [[ ! -f "$candidate" ]] || candidates+=("$candidate")
        done
        if (( ${#candidates[@]} != 1 )); then
            echo "expected one source GGUF in $raw_dir; set INPUT_FILENAME" >&2
            exit 1
        fi
        input="${candidates[0]}"
    fi
    manifest="$raw_dir/config.json"
    [[ -f "$manifest" ]] || manifest="$raw_dir/manifest.json"
    phoneme_config="$raw_dir/piper-phoneme-config.json"

    out_dir="$HF_ROOT/$(hf_package_for "$voice")"
    samples_dir="$out_dir/samples"
    mkdir -p "$samples_dir"

    require_file "$input"
    require_file "$manifest"
    require_file "$phoneme_config"

    text="$(sample_text_for "$language")"

    echo
    echo "=== $voice ==="
    echo "  input:   $input"
    echo "  text:    $text"

    lexicon="$(build_lexicon "$language" "$phoneme_config" "$out_dir" "$text")"

    # filename name | converter --quantize mode
    while read -r quant_name quant_mode; do
        model="$out_dir/model_${quant_name}.gguf"
        wav="$samples_dir/model_${quant_name}.wav"

        if [[ "$quant_name" == q2_k ]]; then
            quantize_q2k "$input" "$manifest" "$phoneme_config" "$lexicon" "$language" "$model"
        else
            convert_quant \
                "$quant_name" "$quant_mode" \
                "$input" "$manifest" "$phoneme_config" "$model"
        fi

        synthesize_sample "$model" "$lexicon" "$text" "$wav"
    done <<'QUANTS'
q8_0 q8_0
q4_0 q4_0_e
q2_k q2_k
QUANTS
done

echo
echo "Done."
