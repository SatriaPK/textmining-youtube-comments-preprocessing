import json
from pathlib import Path

_LEX = Path(__file__).resolve().parents[2] / "data" / "lexicon"

STOPWORDS_ID_PATH = _LEX / "stopwords_id.json"
STOPWORDS_EN_PATH = _LEX / "stopwords_en.json"


def _load_set(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return {w.strip().lower() for w in data if w and w.strip()}


STOPWORDS_ID = _load_set(STOPWORDS_ID_PATH)
STOPWORDS_EN = _load_set(STOPWORDS_EN_PATH)

# Default Indonesian (backward compat).
STOPWORDS = STOPWORDS_ID


def remove_stopwords(tokens: list[str], lang: str = "id") -> list[str]:
    """Filter stopword sesuai bahasa.

    - 'id'      : pakai stoplist Indonesia (1159 kata, negasi dipertahankan)
    - 'en'      : pakai NLTK English stopwords (198 kata)
    - 'unknown' : skip filter (kembalikan tokens apa adanya)
    """
    if lang == "en":
        sw = STOPWORDS_EN
    elif lang == "unknown":
        return list(tokens)
    else:
        sw = STOPWORDS_ID
    return [t for t in tokens if t.lower() not in sw]
