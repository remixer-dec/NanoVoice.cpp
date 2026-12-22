#!/bin/bash
# Disassembles the Atom/Chotu hot paths from a firmware ELF for review.
# Usage: tools/dump_hot_asm.sh [firmware.elf] [output.s]
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
ELF="${1:-$HERE/../../../build/network-tts-extended/src.ino.elf}"
OUT="${2:-$HERE/out/asm/hot.s}"

OBJDUMP="$(command -v xtensa-esp32s3-elf-objdump || command -v xtensa-esp-elf-objdump || true)"
if [[ -z "$OBJDUMP" ]]; then
  OBJDUMP="$(find "$HOME/.arduino15" "$HOME/Library/Arduino15" -name 'xtensa-esp*-elf-objdump' 2>/dev/null | head -1 || true)"
fi
[[ -n "$OBJDUMP" ]] || { echo "no Xtensa objdump found" >&2; exit 1; }
[[ -f "$ELF" ]] || { echo "no ELF at $ELF" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"

# Keep only functions whose demangled name matches the hot paths.
"$OBJDUMP" -d -C -l --no-show-raw-insn "$ELF" | awk '
  /^[0-9a-f]+ <.*>:$/ {
    keep = ($0 ~ /inflect::/ && $0 ~ /Chotu|atom_matrix|matrix_row|matrix_tile|atom_multiply|attention|silu_into|layer_norm|fft|dot\(/) ||
           $0 ~ /<dspm_mult_f32|<dsps_dotprod_f32/
  }
  keep
' > "$OUT"
echo "wrote $(grep -c '^[0-9a-f]* <' "$OUT") functions to $OUT"
