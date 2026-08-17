from __future__ import annotations

import re


ACRONYM_KEY_RE = re.compile(r"[A-Z0-9][A-Z0-9/-]*(?:\s+[A-Z0-9][A-Z0-9/-]*){0,2}")


def valid_acronym_key(value: str) -> bool:
    return bool(ACRONYM_KEY_RE.fullmatch(" ".join(value.split())))


def sanitize_glossary(glossary: dict[str, str]) -> dict[str, str]:
    """Normalize acronym mappings and repair rows split inside a composite key.

    Some 3GPP abbreviation keys contain spaces (for example ``5G VN``). An
    older whitespace parser stored those as ``5G -> VN\t5G Virtual Network``.
    A tab remaining in a meaning is unambiguous evidence of that split.
    """
    cleaned: dict[str, str] = {}
    for raw_key, raw_meaning in glossary.items():
        key = " ".join(str(raw_key).split())
        meaning = str(raw_meaning).strip()
        if "\t" in meaning:
            suffix, repaired_meaning = (part.strip() for part in meaning.split("\t", 1))
            repaired_key = f"{key} {suffix}"
            if valid_acronym_key(repaired_key) and repaired_meaning:
                key, meaning = repaired_key, repaired_meaning
            else:
                continue
        if valid_acronym_key(key) and meaning:
            cleaned[key] = meaning
    return cleaned


def matching_expansions(text: str, glossary: dict[str, str]) -> dict[str, str]:
    """Return non-overlapping acronym matches, preferring composite keys."""
    candidates: list[tuple[int, int, str, str]] = []
    for acronym, meaning in sanitize_glossary(glossary).items():
        for match in re.finditer(rf"(?<![\w/-]){re.escape(acronym)}(?![\w/-])", text, re.I):
            candidates.append((match.start(), match.end(), acronym, meaning))
    selected: list[tuple[int, int, str, str]] = []
    for candidate in sorted(candidates, key=lambda item: (-(item[1] - item[0]), item[0], item[2])):
        if any(candidate[0] < current[1] and current[0] < candidate[1] for current in selected):
            continue
        selected.append(candidate)
    return {acronym: meaning for _, _, acronym, meaning in sorted(selected)}
