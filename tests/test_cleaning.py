# Test untuk app/pipeline/cleaning.py
# Jalankan: pytest tests/test_cleaning.py -v

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.cleaning import clean_post, load_slang_dict, normalize_slang


# clean_post

def test_clean_removes_url_http():
    assert clean_post("cek di https://youtube.com/watch?v=abc keren") == "cek di keren"


def test_clean_removes_url_www():
    assert clean_post("kunjungi www.contoh.id/post sekarang") == "kunjungi sekarang"


def test_clean_removes_mention():
    assert clean_post("hai @user_123 apa kabar") == "hai apa kabar"


def test_clean_removes_hashtag():
    assert clean_post("seru banget #viral #2026 ya") == "seru banget ya"


def test_clean_removes_emoji():
    assert clean_post("mantap 😂🔥 banget") == "mantap banget"


def test_clean_lowercases_text():
    assert clean_post("HALO Dunia INI Test") == "halo dunia ini test"


def test_clean_collapses_repeated_chars():
    # "bangettttt" -> "bangett" (max 2 berturut-turut)
    assert clean_post("bangettttt yaa keeereeeen") == "bangett yaa keereen"


def test_clean_normalizes_whitespace():
    assert clean_post("  halo   dunia\t\nguys  ") == "halo dunia guys"


def test_clean_removes_punctuation_and_symbols():
    assert clean_post("wow!!! keren, bgt... (asli)") == "wow keren bgt asli"


def test_clean_keeps_alphanumeric_and_apostrophe():
    assert clean_post("video2 ini emang t'lah viral 100%") == "video2 ini emang t'lah viral 100"


def test_clean_handles_empty_and_none():
    assert clean_post("") == ""
    assert clean_post(None) == ""
    assert clean_post(123) == ""


def test_clean_only_url_returns_empty():
    assert clean_post("https://t.co/abc") == ""


# normalize_slang

def test_normalize_slang_basic():
    d = {"gw": "saya", "udh": "sudah", "bgt": "banget"}
    assert normalize_slang("gw udh ngantuk bgt", d) == "saya sudah ngantuk banget"


def test_normalize_slang_case_insensitive_lookup():
    d = {"yg": "yang"}
    assert normalize_slang("YG bagus", d) == "yang bagus"


def test_normalize_slang_preserves_non_slang():
    d = {"bgt": "banget"}
    assert normalize_slang("video ini keren", d) == "video ini keren"


def test_normalize_slang_handles_empty_dict():
    assert normalize_slang("gw udh tidur", {}) == "gw udh tidur"


def test_normalize_slang_handles_empty_text():
    assert normalize_slang("", {"gw": "saya"}) == ""
    assert normalize_slang(None, {"gw": "saya"}) == ""


def test_normalize_slang_default_dict_loaded_from_file():
    # Pastikan kamus default >= 50 entry sesuai TASKS.md
    d = load_slang_dict()
    assert isinstance(d, dict)
    assert len(d) >= 50


def test_normalize_slang_default_known_entries():
    d = load_slang_dict()
    assert d.get("gw") == "saya"
    assert d.get("yg") == "yang"
    assert d.get("bgt") == "banget"


def test_normalize_slang_with_punctuation_in_text():
    d = {"bgt": "banget"}
    assert normalize_slang("keren, bgt!", d) == "keren, banget!"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
