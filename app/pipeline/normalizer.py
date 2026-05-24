import json
from pathlib import Path

STOPWORDS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "lexicon" / "stopwords-id.json"
)


def _load_stopwords() -> set[str]:
    with STOPWORDS_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return {w.strip().lower() for w in data if w and w.strip()}


STOPWORDS = _load_stopwords()


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token.lower() not in STOPWORDS]

