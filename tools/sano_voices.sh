#!/usr/bin/env bash
# Shared voice selection for the Sano batch scripts. Source after path defaults.

reference_package_for() {
    if [[ -d "$SANO_REF/$1" ]]; then
        printf '%s\n' "$1"
        return
    fi
    case "$1" in
        amy) echo "amy-en-1p46m" ;;
        amy-small) echo "amy-small-raw" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

hf_package_for() {
    printf '%s\n' "$1"
}

sano_language_for() {
    "$PYTHON" -c '
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("piper-phoneme-config.json", "config.json", "manifest.json"):
    path = root / name
    if not path.is_file():
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    value = data.get("espeak_voice") or (data.get("espeak") or {}).get("voice") or data.get("language") or data.get("lang")
    if isinstance(value, dict):
        value = value.get("code")
    if value:
        print(str(value).strip().lower().replace("_", "-").split("-", 1)[0])
        sys.exit(0)
sys.exit("missing language metadata in " + str(root))
' "$1"
}

sample_text_for() {
    if [[ -n "$TEXT_OVERRIDE" ]]; then
        printf '%s\n' "$TEXT_OVERRIDE"
        return
    fi
    case "$1" in
        en) echo "Hello, this is a Sano Piperlite test." ;;
        vi) echo "Xin chào, đây là bài kiểm tra Sano Piperlite." ;;
        id) echo "Halo, ini adalah pengujian Sano Piperlite." ;;
        ru) echo "Привет, это проверка Sano Piperlite." ;;
        de) echo "Hallo, dies ist ein Test der deutschen Sprache." ;;
        tr) echo "Merhaba, bu Türkçe bir konuşma denemesidir." ;;
        fr) echo "Bonjour, ceci est un test de la voix française." ;;
        es) echo "Hola, esta es una prueba de la voz en español." ;;
        it) echo "Ciao, questa è una prova della voce italiana." ;;
        pt) echo "Olá, este é um teste da voz em português." ;;
        ro) echo "Salut, acesta este un test al vocii în limba română." ;;
        cs) echo "Dobrý den, toto je zkouška českého hlasu." ;;
        ar) echo "مرحبا، هذا اختبار للصوت العربي." ;;
        *) echo "no sample for language $1; supply --text or TEXT" >&2; return 2 ;;
    esac
}

sano_select_voices() {
    # Leading arguments are this script's historical defaults, then -- and CLI.
    local defaults=() languages=() values=() selected=()
    local directory voice language requested matched
    while [[ "$1" != -- ]]; do defaults+=("$1"); shift; done
    shift
    VOICES=()
    TEXT_OVERRIDE="${TEXT:-}"
    while (( $# )); do
        case "$1" in
            --language|-l)
                [[ $# -ge 2 && -n "$2" ]] || { echo "--language requires a code" >&2; return 2; }
                IFS=',' read -r -a values <<< "$2"
                languages+=("${values[@]}")
                shift 2 ;;
            --text)
                [[ $# -ge 2 && -n "$2" ]] || { echo "--text requires text" >&2; return 2; }
                TEXT_OVERRIDE="$2"
                shift 2 ;;
            --help|-h)
                echo "Usage: $0 [--language CODE[,CODE...]] [--text TEXT] [VOICE ...]"
                echo "Language filters discover local packages; positional voices narrow the selection."
                return 0 ;;
            -*) echo "unknown option: $1" >&2; return 2 ;;
            *) VOICES+=("$1"); shift ;;
        esac
    done
    if (( ${#VOICES[@]} == 0 )); then
        if (( ${#languages[@]} == 0 )); then
            VOICES=("${defaults[@]}")
        else
            for directory in "$SANO_REF"/*; do
                [[ -f "$directory/piper-phoneme-config.json" ]] || continue
                voice="${directory##*/}"
                case "$voice" in
                    amy-en-1p46m) voice=amy ;;
                    amy-small-raw) voice=amy-small ;;
                esac
                VOICES+=("$voice")
            done
        fi
    fi
    for voice in "${VOICES[@]}"; do
        [[ "$voice" != *[!a-zA-Z0-9_-]* ]] || { echo "invalid voice name: $voice" >&2; return 2; }
        if (( ${#languages[@]} )); then
            directory="$SANO_REF/$(reference_package_for "$voice")"
            language="$(sano_language_for "$directory")" || return
            matched=false
            for requested in "${languages[@]}"; do
                requested="$(printf '%s' "$requested" | tr '[:upper:]_' '[:lower:]-')"
                [[ "$language" == "${requested%%-*}" ]] && matched=true
            done
            [[ "$matched" == true ]] || continue
        fi
        selected+=("$voice")
    done
    VOICES=("${selected[@]}")
    (( ${#VOICES[@]} )) || { echo "no local Sano voices match the selection" >&2; return 2; }
}
