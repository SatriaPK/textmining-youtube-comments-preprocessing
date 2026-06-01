# Smart stemming multi-bahasa.
# - id : Sastrawi rule-based (Nazief-Adriani) untuk Indonesian
# - en : nltk PorterStemmer untuk English
# - unknown : skip stemming (return tokens apa adanya)
#
# Cache per-kata pakai lru_cache: corpus mengikuti distribusi Zipf, kata berulang
# hanya distem sekali per worker. Cap 200k entries per stemmer (~10MB).

from functools import lru_cache

from nltk.stem import PorterStemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Sastrawi (Indonesian)
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Porter (English)
_porter = PorterStemmer()


@lru_cache(maxsize=200_000)
def _stem_word_id(word: str) -> str:
    return stemmer.stem(word)


@lru_cache(maxsize=200_000)
def _stem_word_en(word: str) -> str:
    return _porter.stem(word)


def stem_tokens(tokens: list[str]) -> list[str]:
    """Default Indonesian (Sastrawi). Backward compat untuk caller lama."""
    return [_stem_word_id(t) for t in tokens]


def stem_tokens_smart(tokens: list[str], lang: str) -> list[str]:
    """Route stemming berdasarkan lang: id|en|unknown.

    - 'en'      : PorterStemmer (nltk)
    - 'unknown' : skip stemming (komentar terlalu pendek / ambigu)
    - else (id default) : Sastrawi
    """
    if not tokens:
        return []
    if lang == "en":
        return [_stem_word_en(t) for t in tokens]
    if lang == "unknown":
        return list(tokens)
    return [_stem_word_id(t) for t in tokens]


def stem_cache_info() -> dict:
    return {
        "id": _stem_word_id.cache_info()._asdict(),
        "en": _stem_word_en.cache_info()._asdict(),
    }


def stem_cache_clear() -> None:
    _stem_word_id.cache_clear()
    _stem_word_en.cache_clear()
