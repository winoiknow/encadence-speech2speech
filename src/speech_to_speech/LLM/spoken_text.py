# Copyright 2026 winoiknow (Eric Alborn, Anteon Group)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Makes replies fit to be spoken. See docs/SETTINGS_AND_PROMPTS.md."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

_QUOTES = str.maketrans("‘’“”", "''\"\"")

# Besides letters, digits, accents and spaces. All of ASCII's signs, then those of other languages.
_SIGNS = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~…–—€£¥₹₽¢¿¡«»„、。，！？；：（）「」『』・।॥،؛؟")

LANGUAGES = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "zh": "Chinese",
}


@lru_cache(maxsize=4096)
def _speakable(char: str) -> bool:
    if char.isalnum() or char.isspace() or char in _SIGNS:
        return True
    # Accents and vowel signs, but not the variation selectors that belong to emoji.
    return unicodedata.category(char) in ("Mn", "Mc") and not unicodedata.name(char, "").startswith("VARIATION")


def for_speech(text: str) -> str:
    """The text without emoji and other signs that can't be spoken."""
    return "".join(filter(_speakable, text.translate(_QUOTES)))


def spoken_language(code: str | None) -> tuple[str | None, str | None]:
    """The code without ``-auto``, and the English name of the language if we know it."""
    code = code.removesuffix("-auto") if code else code
    return code, LANGUAGES.get(code or "")
