# Language identification via fasttext lid.176.ftz.
# Lazy-load model di worker pertama-kali pakai. Return "id" | "en" | "unknown".
# Default ke "id" untuk hasil tidak yakin (Sastrawi stemmer pada EN = identity = aman).
# "unknown" hanya untuk komentar terlalu pendek / kosong (skip stemming).

from __future__ import annotations

import contextlib
import os
import sys
from functools import lru_cache
from typing import Optional

import fasttext


@contextlib.contextmanager
def _silence_stderr():
    """Bungkam stderr di level OS (fasttext C++ pakai stderr langsung,
    bukan Python warnings, jadi contextlib.redirect_stderr saja tidak cukup)."""
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)

_MODEL_PATH = os.environ.get(
    "FASTTEXT_LID_MODEL",
    "data/models/lid.176.ftz",
)

_model: Optional[object] = None

EN_THRESHOLD = 0.30  # re-ranked di antara {en, id} saja
MIN_WORDS = 3
MIN_CHARS = 10
_TOPK = 10


def _get_model():
    global _model
    if _model is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"fasttext lid model tidak ditemukan: {_MODEL_PATH}. "
                f"Download: curl -L -o {_MODEL_PATH} "
                f"https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
            )
        # Bungkam warning "Warning: load_model does not return..." dari fasttext C++.
        with _silence_stderr():
            _model = fasttext.load_model(_MODEL_PATH)
    return _model


@lru_cache(maxsize=50_000)
def detect_lang(text: str) -> str:
    if not text:
        return "unknown"
    stripped = text.strip()
    if len(stripped) < MIN_CHARS or len(stripped.split()) < MIN_WORDS:
        return "unknown"
    try:
        # fasttext predict tidak suka newline
        clean = stripped.replace("\n", " ")
        labels, probs = _get_model().predict(clean, k=_TOPK)
        # Re-rank: hanya pertimbangkan {en, id}, abaikan bahasa lain (sv, de, dll)
        # yang sering jadi misclass untuk komentar slang campuran.
        en_prob = 0.0
        id_prob = 0.0
        for lab, prob in zip(labels, probs):
            l = lab.replace("__label__", "")
            if l == "en":
                en_prob = float(prob)
            elif l == "id":
                id_prob = float(prob)
        if en_prob > id_prob and en_prob >= EN_THRESHOLD:
            return "en"
        return "id"  # default safe: Sastrawi pada EN = identity
    except Exception:
        return "id"
