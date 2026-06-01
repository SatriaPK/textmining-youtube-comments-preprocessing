# Stemming Sastrawi (rule-based Indonesian) untuk ubah kata berimbuhan jadi kata dasar.
# Cache per-kata pakai lru_cache: corpus mengikuti distribusi Zipf, kata berulang
# hanya distem sekali per worker. Cap 200k entries (~10MB).

from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

factory = StemmerFactory()
stemmer = factory.create_stemmer()


@lru_cache(maxsize=200_000)
def _stem_word(word: str) -> str:
    return stemmer.stem(word)


def stem_tokens(tokens: list[str]) -> list[str]:
    return [_stem_word(t) for t in tokens]


def stem_cache_info():
    return _stem_word.cache_info()


def stem_cache_clear() -> None:
    _stem_word.cache_clear()
