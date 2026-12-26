"""Shared word boundaries for offline lexical overlap metrics."""

from __future__ import annotations

import unicodedata


def tokens(text: str) -> list[str]:
    """Keep letters, numbers and attached marks together across scripts."""
    words = []
    current = []
    for char in unicodedata.normalize("NFC", text.casefold()):
        if (
            char.isalnum()
            or char == "'"
            or (current and unicodedata.category(char).startswith("M"))
        ):
            current.append(char)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return words
