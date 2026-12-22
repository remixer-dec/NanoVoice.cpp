#!/usr/bin/env bash
# Copies the runtime files of the hf/ packages to an SD card's tts/ folder, one
# model per voice (Atom and Chotu use only the first GGUF of their folder):
#
#   tools/copy-to-sd.sh [--dry-run] [--quant Q] SD_ROOT [v1 v2 sano atom chotu]
#
# SD_ROOT is the mounted card (/Volumes/NO NAME). Without family names, all are
# copied; Inflect-Micro never is. The folders written here are mirrored: files
# left from older copies (lexicon.snl, lexicon.alx, ruleset.snl, other quants)
# are removed, so the device never picks an outdated lexicon.
# Other entries in tts/ are only listed, as the device finds models there too.
# --quant picks one quantization for every family (default: q4_0_E for V1,
# q4_0 otherwise); a family without that file keeps its default.
# Works with macOS's bash 3.2.
set -euo pipefail

HF="${HF:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/hf}"
DRY_RUN=0
QUANT=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --quant) QUANT="$2"; shift 2 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
[[ $# -ge 1 ]] || { sed -n '2,14p' "$0" >&2; exit 2; }
SD="$1/tts"
shift
FAMILIES="${*:-v1 v2 sano atom chotu}"

CP=(cp)
[[ "$(uname)" == Darwin ]] && CP=(cp -X) # no ._ files for extended attributes

PLAN=  # "destination<TAB>source" lines, relative to $SD
add() { PLAN+="$1"$'\t'"$2"$'\n'; }

# Prints the package's model file for the chosen quantization: PREFIX + quant + .gguf.
pick() {
    local prefix="$1" default="$2" quant="${QUANT:-$2}"
    if [[ ! -f "$prefix$quant.gguf" ]]; then
        [[ -n "$QUANT" ]] && echo "note: no $quant in ${prefix%/*}, using $default" >&2
        quant="$default"
    fi
    [[ -f "$prefix$quant.gguf" ]] || { echo "missing $prefix$quant.gguf" >&2; exit 1; }
    printf '%s\n' "$prefix$quant.gguf"
}

MANAGED=
for family in $FAMILIES; do
    case "$family" in
    v1)
        MANAGED+=" InflectV1"
        v1="$HF/quantized-weights"
        for part in acoustic vocoder; do
            model="$(pick "$v1/$part/inflect_${part}_" q4_0_E)"
            add "InflectV1/$part/${model##*/}" "$model"
        done
        add InflectV1/cmudict.bin "$v1/cmudict.bin"
        add InflectV1/cmudict.idx "$v1/cmudict.idx"
        ;;
    v2)
        MANAGED+=" InflectNanoV2"
        v2="$HF/Inflect-Nano-v2-GGUF"
        model="$(pick "$v2/inflect_nano_v2_" q4_0)"
        add "InflectNanoV2/${model##*/}" "$model"
        add InflectNanoV2/lexicon.bin "$v2/lexicon.bin"
        ;;
    sano)
        MANAGED+=" Sano"
        for voice in "$HF"/sanoTTS-GGUF/*/; do
            voice="${voice%/}"
            name="${voice##*/}"
            model="$(pick "$voice/model_" q4_0)"
            add "Sano/$name/${model##*/}" "$model"
            add "Sano/$name/lexicon.nvl" "$voice/lexicon.nvl"
        done
        ;;
    atom|chotu)
        if [[ "$family" == atom ]]; then
            folder=InflectAtomV3 package="$HF/Inflect-Atom-v3-GGUF" prefix=inflect_atom_v3_
        else
            folder=ChotuV03 package="$HF/Chotu-TTS-v0.3-GGUF" prefix=chotu_tts_v0_3_
        fi
        MANAGED+=" $folder"
        model="$(pick "$package/$prefix" q4_0)"
        add "$folder/${model##*/}" "$model"
        add "$folder/lexicon.nvl" "$package/lexicon.nvl"
        ;;
    *) echo "unknown family: $family (v1 v2 sano atom chotu)" >&2; exit 2 ;;
    esac
done

run() {
    echo "$*"
    [[ $DRY_RUN == 1 ]] || "$@"
}

copied=0 unchanged=0 removed=0
while IFS=$'\t' read -r dest src; do
    [[ -n "$dest" ]] || continue
    if [[ -f "$SD/$dest" ]] && cmp -s "$src" "$SD/$dest"; then
        unchanged=$((unchanged + 1))
        continue
    fi
    [[ $DRY_RUN == 1 ]] || mkdir -p "$(dirname "$SD/$dest")"
    run "${CP[@]}" "$src" "$SD/$dest"
    copied=$((copied + 1))
done <<< "$PLAN"

for folder in $MANAGED; do
    [[ -d "$SD/$folder" ]] || continue
    while IFS= read -r file; do
        dest="${file#"$SD"/}"
        if ! printf '%s' "$PLAN" | cut -f1 | grep -Fxq -- "$dest"; then
            run rm -f "$file"
            removed=$((removed + 1))
        fi
    done < <(find "$SD/$folder" -type f)
    [[ $DRY_RUN == 1 ]] || find "$SD/$folder" -mindepth 1 -type d -empty -delete
done

if [[ -d "$SD" ]]; then
    for entry in "$SD"/*; do
        [[ -e "$entry" ]] || continue
        case " InflectV1 InflectNanoV2 Sano InflectAtomV3 ChotuV03 " in *" ${entry##*/} "*) continue ;; esac
        echo "not managed, left as is: $entry"
    done
fi
[[ $DRY_RUN == 1 ]] && echo "dry run:"
echo "copied $copied, unchanged $unchanged, removed $removed"
