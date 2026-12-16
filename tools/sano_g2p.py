"""Small phonetic fallback units for unfamiliar words.

These approximate local pronunciation, not English pronunciation of imported
names. Store voice-mapped IDs in the lexicon so the runtime needs no fixed IPA
ID table or phonemizer. Dictionary pronunciations always take precedence.
"""

from collections import Counter


LANGUAGE_LETTERS = {
    "de": "äöüßẞ",
    "tr": "çğıİöşü",
    "ru": "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "fr": "àâæçéèêëîïôœùûüÿ",
    "es": "áéíóúüñ",
    "it": "àèéìíîòóùú",
    "pt": "áàâãçéêíóôõúü",
    "ro": "ăâîșțşţ",
    "cs": "áčďéěíňóřšťúůýž",
    "ar": "ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهويىة",
    "vi": "ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ"
          + "".join(chr(codepoint) for codepoint in range(0x1ea0, 0x1efa)),
}


def alphabet_characters(language: str) -> str:
    """Characters to phonemize offline for the existing OOV spelling path."""
    letters = LANGUAGE_LETTERS.get(language, "")
    if language == "ru":
        letters = letters.replace("ь", "").replace("ъ", "")
    return "abcdefghijklmnopqrstuvwxyz0123456789" + letters + letters.upper()


def russian_phonetic_units(
    id_map: dict[str, int], words=(),
) -> list[tuple[str, bytes]]:
    """Build bounded sound fragments for OOV approximation, using voice IDs.

    Whole-word eSpeak entries remain authoritative. These units supply sounds
    for unmatched parts, including consonant clusters, softening and final
    devoicing. They contain no alphabet names. Russian OOV stress and vowel
    reduction cannot be recovered exactly from spelling alone.
    """
    consonants = {
        "б": "b", "в": "v", "г": "ɡ", "д": "d", "ж": "ʐ", "з": "z",
        "й": "j", "к": "k", "л": "ɫ", "м": "m", "н": "n", "п": "p",
        "р": "r", "с": "s", "т": "t", "ф": "f", "х": "x", "ц": "ts",
        "ч": "tɕ", "ш": "ʂ", "щ": "ɕː",
    }
    vowels = {
        "а": "a", "о": "o", "у": "u", "э": "ɛ", "ы": "ɨ",
        "и": "i", "е": "e", "ё": "o", "ю": "u", "я": "a",
    }
    devoiced = dict(zip("бвгджз", "пфктшс"))
    softenable = "бвгдзклмнпрстфх"
    clusters = Counter()
    for word in words:
        for size in (2, 3):
            for start in range(len(word) - size + 1):
                cluster = word[start:start + size]
                if all(char in consonants for char in cluster):
                    clusters[cluster] += 1
    # Keep the most useful clusters bounded even with very large word lists.
    onsets = sorted(set(consonants) | {
        cluster for cluster, _ in sorted(
            clusters.items(), key=lambda row: (-row[1], row[0])
        )[:128]
    })

    def onset_ipa(onset, soft=False, final=False):
        last = devoiced.get(onset[-1], onset[-1]) if final else onset[-1]
        tail = consonants[last]
        if soft and last in softenable:
            tail = ("l" if last == "л" else tail) + "ʲ"
        return "".join(consonants[char] for char in onset[:-1]) + tail

    units = {"@g2p:stress": "ˈ", "@g2p:secondary": "ˌ"}
    prefix = "@g2p:ru:"
    for letter, ipa in vowels.items():
        units[prefix + letter] = ("j" if letter in "еёюя" else "") + "ˈ" + ipa
    for onset in onsets:
        for sign in ("", "ь", "ъ"):
            spelling = onset + sign
            units[prefix + spelling] = onset_ipa(onset, soft=sign == "ь")
            units[prefix + "final:" + spelling] = onset_ipa(
                onset, soft=sign == "ь", final=True,
            )
        for letter, ipa in vowels.items():
            soft = letter in "еёиюя"
            vowel = "ɨ" if letter == "и" and onset[-1] in "жшц" else ipa
            units[prefix + onset + letter] = onset_ipa(onset, soft=soft) + "ˈ" + vowel
            if letter in "еёиюя":
                for sign in ("ь", "ъ"):
                    units[prefix + onset + sign + letter] = (
                        onset_ipa(onset, soft=sign == "ь") + "jˈ" + ipa
                    )
    # Common spelling sequences with sounds not obtained by simple concatenation.
    for spelling, ipa in {
        "тся": "tsˈa", "ться": "tsˈa", "сч": "ɕː", "зч": "ɕː",
        "сш": "ʂː", "зш": "ʂː",
    }.items():
        units[prefix + spelling] = ipa
    return [(key, bytes(id_map[symbol] for symbol in ipa))
            for key, ipa in sorted(units.items())]


def phonetic_units(language: str, id_map: dict[str, int], words=()) -> list[tuple[str, bytes]]:
    if language == "ru":
        return russian_phonetic_units(id_map, words)
    if language not in ("vi", "id"):
        return []

    units = {
        "a": "a", "b": "b", "c": "tʃ", "d": "d", "e": "ə", "f": "f",
        "g": "ɡ", "h": "h", "i": "i", "j": "dʒ", "k": "k", "l": "l",
        "m": "m", "n": "n", "o": "o", "p": "p", "q": "k", "r": "r",
        "s": "s", "t": "t", "u": "u", "v": "f", "w": "w", "x": "ks",
        "y": "j", "z": "z", "ng": "ŋ", "ny": "ɲ", "sy": "ʃ", "kh": "x",
    }
    if language == "vi":
        units.update({
            "a": "aː", "c": "k", "d": "z", "e": "ɛ", "g": "ɣ",
            "j": "z", "o": "ɔ", "r": "z", "v": "v", "x": "s", "y": "i",
            "ch": "tʃ", "gh": "ɣ", "gi": "z", "ngh": "ŋ", "nh": "ɲ",
            "ph": "f", "qu": "kw", "th": "t", "tr": "tʃ",
        })
        del units["ny"]
        del units["sy"]
    units["stress"] = "ˈ"
    return [("@g2p:" + spelling, bytes(id_map[symbol] for symbol in ipa))
            for spelling, ipa in sorted(units.items())]
