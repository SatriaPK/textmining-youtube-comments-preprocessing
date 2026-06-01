# Text cleaning untuk komentar YouTube / Twitter Bahasa Indonesia.
# clean_post: URL, mention, hashtag, emoji, repeated chars, whitespace, lowercase.
# normalize_slang: ganti slang/singkatan dengan bentuk baku via kamus.

from __future__ import annotations

import json
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Optional

try:
    import emoji as _emoji_lib
except ImportError:
    _emoji_lib = None

logger = logging.getLogger(__name__)

_LEX = Path(__file__).resolve().parents[2] / "data" / "lexicon"
SLANG_PATHS = {
    "id": _LEX / "slang_dict_id.json",
    "en": _LEX / "slang_dict_en.json",
}
DEFAULT_SLANG_PATH = SLANG_PATHS["id"]  # backward compat

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_LATIN_RE = re.compile(r"[^a-z0-9\s']")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def clean_post(text: Optional[str]) -> str:
    if not text or not isinstance(text, str):
        return ""

    s = unicodedata.normalize("NFKC", text)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _HASHTAG_RE.sub(" ", s)
    s = _strip_emoji(s)
    s = s.lower()
    s = _REPEAT_CHAR_RE.sub(r"\1\1", s)
    s = _NON_LATIN_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def normalize_slang(
    text: Optional[str],
    slang_dict: Optional[dict] = None,
    lang: str = "id",
) -> str:
    """Replace slang per-token. Routing per bahasa (id|en).

    'unknown' lang -> skip normalisasi (kembalikan teks apa adanya).
    """
    if not text or not isinstance(text, str):
        return ""

    if lang == "unknown":
        return text

    mapping = slang_dict if slang_dict is not None else load_slang_dict(lang=lang)
    if not mapping:
        return text

    def _replace(match: re.Match) -> str:
        tok = match.group(0)
        return mapping.get(tok.lower(), tok)

    return _TOKEN_RE.sub(_replace, text)


@lru_cache(maxsize=4)
def load_slang_dict(
    path: Optional[str | Path] = None,
    *,
    lang: str = "id",
) -> dict:
    if path is not None:
        p = Path(path)
    else:
        p = SLANG_PATHS.get(lang, DEFAULT_SLANG_PATH)
    if not p.exists():
        logger.warning("Slang dict tidak ditemukan: %s", p)
        return {}
    try:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Gagal load slang dict (%s): %s", p, exc)
        return {}
    return {str(k).lower(): str(v).lower() for k, v in raw.items()}


def _strip_emoji(text: str) -> str:
    if _emoji_lib is not None:
        try:
            return _emoji_lib.replace_emoji(text, replace=" ")
        except Exception:  # noqa: BLE001
            pass
    return "".join(
        ch for ch in text if not unicodedata.category(ch).startswith("So")
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s :: %(message)s")
    sample = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Halooo gaesss!! 😂 Cek https://yt.be/abc @user1 #seru bangettttt yaa"
    )
    cleaned = clean_post(sample)
    normalized = normalize_slang(cleaned)
    print(f"raw       : {sample}")
    print(f"cleaned   : {cleaned}")
    print(f"normalized: {normalized}")