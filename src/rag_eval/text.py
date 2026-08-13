from __future__ import annotations

import re
from collections import Counter


TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")
STOPWORDS = frozenset({
    "и", "в", "во", "на", "с", "со", "для", "по", "из", "к", "как", "что",
    "это", "а", "или", "при", "до", "от", "the", "a", "an", "of", "to", "is",
})

RUSSIAN_ENDINGS = tuple(sorted({
    "иями", "ями", "ами", "его", "ого", "ему", "ому", "иях", "ах", "ях",
    "ить", "ыть", "ать", "ять", "еть", "уть", "ться", "ти", "ть",
    "ыми", "ими", "ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие",
    "ов", "ев", "ей", "ам", "ям", "ом", "ем", "ую", "юю", "а", "я",
    "ы", "и", "у", "ю", "е", "о",
}, key=len, reverse=True))

NORMALIZATION_ALIASES = {
    "вернут": "возврат",
    "верну": "возврат",
    "возврат": "возврат",
}


def normalize_token(token: str) -> str:
    token = token.lower().replace("ё", "е")
    if not re.fullmatch(r"[а-я]+", token) or len(token) <= 4:
        return token
    for ending in RUSSIAN_ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= 3:
            token = token[:-len(ending)]
            break
    return NORMALIZATION_ALIASES.get(token, token)


def tokenize(text: str) -> list[str]:
    return [
        normalize_token(token)
        for token in TOKEN_RE.findall(text)
        if token.lower().replace("ё", "е") not in STOPWORDS
    ]


def term_frequencies(text: str) -> Counter[str]:
    return Counter(tokenize(text))
